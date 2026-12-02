from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _Residual34Block(nn.Module):
    """Standard ResNet basic block, with torchvision-compatible checkpoint keys."""
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = None if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        residual = x if self.downsample is None else self.downsample(x)
        features = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(features)) + residual)


class _ResNet34ForCheckpoint(nn.Module):
    """Inference fallback when torchvision is absent; never downloads pretrained weights.

    Architecture reference: the official torchvision ResNet34 (3, 4, 6, 3)
    basic-block configuration, https://docs.pytorch.org/vision/stable/_modules/torchvision/models/resnet.html.
    All trained tensors must subsequently be supplied by strict checkpoint loading.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        cin = 64
        for stage, (cout, count) in enumerate(zip((64, 128, 256, 512), (3, 4, 6, 3)), 1):
            stride = 1 if stage == 1 else 2
            blocks = [_Residual34Block(cin, cout, stride)]
            blocks.extend(_Residual34Block(cout, cout) for _ in range(count - 1))
            setattr(self, f"layer{stage}", nn.Sequential(*blocks))
            cin = cout


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        groups = min(8, cout)
        while cout % groups:
            groups -= 1
        self.body = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout), nn.SiLU(),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(groups, cout))
        self.shortcut = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        return F.silu(self.body(x) + self.shortcut(x))


class Attention(nn.Module):
    def __init__(self, skip, decoder):
        super().__init__()
        mid = max(8, skip // 2)
        self.skip = nn.Conv2d(skip, mid, 1)
        self.decoder = nn.Conv2d(decoder, mid, 1)
        self.gate = nn.Sequential(nn.SiLU(), nn.Conv2d(mid, 1, 1), nn.Sigmoid())

    def forward(self, x, decoder):
        return x * self.gate(self.skip(x) + self.decoder(decoder))


class Decoder(nn.Module):
    def __init__(self, cin, skip, cout):
        super().__init__()
        self.attention = Attention(skip, cin)
        self.block = Block(cin + skip, cout)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.block(torch.cat([x, self.attention(skip, x)], dim=1))


class SegmentationModel(nn.Module):
    def __init__(self, encoder="compact", base=24, pretrained=False):
        super().__init__()
        self.encoder_name = encoder
        self.config = {"encoder": encoder, "base": base, "pretrained": False}
        if encoder == "resnet34":
            try:
                from torchvision.models import ResNet34_Weights, resnet34
            except (ImportError, RuntimeError) as exc:
                if pretrained:
                    raise RuntimeError("ImageNet initialization needs a torch-compatible torchvision installation.") from exc
                backbone = _ResNet34ForCheckpoint()
            else:
                backbone = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
            old = backbone.conv1
            conv = nn.Conv2d(5, 64, 7, stride=2, padding=3, bias=False)
            if pretrained:
                with torch.no_grad():
                    conv.weight.copy_(old.weight.mean(dim=1, keepdim=True).repeat(1, 5, 1, 1) * (3 / 5))
            self.stem = nn.Sequential(conv, backbone.bn1, backbone.relu)
            self.encoders = nn.ModuleList([nn.Sequential(backbone.maxpool, backbone.layer1), backbone.layer2,
                                          backbone.layer3, backbone.layer4])
            channels = [64, 64, 128, 256, 512]
            self.full = Block(5, 24)
            self.output_decoder = Decoder(32, 24, 24)
            out = 24
        elif encoder == "compact":
            self.stem = Block(5, base)
            self.encoders = nn.ModuleList([nn.Sequential(nn.MaxPool2d(2), Block(base * 2**i, base * 2**(i + 1))) for i in range(4)])
            channels = [base * 2**i for i in range(5)]
            out = base
        else:
            raise ValueError(f"Unknown encoder {encoder}")
        couts = [256, 128, 64, 32] if encoder == "resnet34" else list(reversed(channels[:-1]))
        self.decoders = nn.ModuleList()
        cin = channels[-1]
        for skip, cout in zip(reversed(channels[:-1]), couts):
            self.decoders.append(Decoder(cin, skip, cout))
            cin = cout
        self.head = nn.Conv2d(out, 3, 1)

    def forward(self, x):
        original = x
        # ImageNet encoders expect a normalized input; compact runs use the same fixed scaling.
        x = (x - 0.5) / 0.25
        features = [self.stem(x)]
        for layer in self.encoders:
            features.append(layer(features[-1]))
        x = features[-1]
        for decoder, skip in zip(self.decoders, reversed(features[:-1])):
            x = decoder(x, skip)
        if self.encoder_name == "resnet34":
            x = self.output_decoder(x, self.full((original - 0.5) / 0.25))
        return self.head(x)


class SegmentationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("weights", torch.tensor([0.15, 1.0, 3.0]))

    def forward(self, logits, target):
        logits = logits.float()
        probs = logits.softmax(1)
        # Overlapping regions: whole liver includes tumor; tumor is evaluated separately.
        p = torch.stack([probs[:, 1:].sum(1), probs[:, 2]], dim=1)
        g = torch.stack([target > 0, target == 2], dim=1).float()
        dims = (0, 2, 3)
        dice = (2 * (p * g).sum(dims) + 1e-5) / (p.sum(dims) + g.sum(dims) + 1e-5)
        ce = F.cross_entropy(logits, target, weight=self.weights)
        unweighted_ce = F.cross_entropy(logits, target, reduction="none")
        focal = ((1 - torch.exp(-unweighted_ce))**2 * unweighted_ce).mean()
        return (1 - dice.mean()) + 0.5 * ce + 0.25 * focal
