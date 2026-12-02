import torch
import pytest
import builtins

from liver_tumor.model import _Residual34Block, SegmentationModel


def test_residual_identity_when_convolutions_are_zero():
    block = _Residual34Block(8, 8).eval()
    with torch.no_grad():
        block.conv1.weight.zero_()
        block.conv2.weight.zero_()
    x = torch.randn(2, 8, 16, 16)
    torch.testing.assert_close(block(x), x.relu())


def test_resnet34_checkpoint_tensor_names_and_full_resolution_output():
    torch.set_num_threads(2)
    model = SegmentationModel(encoder="resnet34", pretrained=False).eval()
    state = model.state_dict()
    assert state["stem.0.weight"].shape == (64, 5, 7, 7)
    assert state["encoders.0.1.2.conv2.weight"].shape == (64, 64, 3, 3)
    assert state["encoders.2.5.conv2.weight"].shape == (256, 256, 3, 3)
    assert state["encoders.3.2.conv2.weight"].shape == (512, 512, 3, 3)
    with torch.inference_mode():
        output = model(torch.rand(1, 5, 64, 64))
    assert output.shape == (1, 3, 64, 64)
    assert torch.isfinite(output).all()


def test_fallback_matches_official_torchvision_forward(monkeypatch):
    pytest.importorskip("torchvision")
    torch.set_num_threads(2)
    official = SegmentationModel(encoder="resnet34", pretrained=False).eval()
    original_import = builtins.__import__
    def no_torchvision(name, *args, **kwargs):
        if name.startswith("torchvision"):
            raise ImportError("Test the standalone inference fallback")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", no_torchvision)
    standalone = SegmentationModel(encoder="resnet34", pretrained=False).eval()
    standalone.load_state_dict(official.state_dict(), strict=True)
    x = torch.rand(2, 5, 64, 64)
    with torch.inference_mode():
        torch.testing.assert_close(official(x), standalone(x), rtol=1e-5, atol=1e-6)
