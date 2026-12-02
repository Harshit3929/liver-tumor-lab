from __future__ import annotations

import argparse
import json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="liver-tumor", description="Liver Tumor Lab: train, evaluate, and inspect CT segmentation")
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("download", help="Acquire paired labeled MSD cases using resumable HTTP ranges")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    p = subs.add_parser("prepare", help="Validate CT geometry, prepare caches, and freeze patient splits")
    p.add_argument("--source", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--seed", type=int, default=42)
    p = subs.add_parser("train")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--encoder", choices=["compact", "resnet34"], default="resnet34")
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--base", type=int, default=24)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--context-mm", type=float, default=2.5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-hours", type=float, default=7)
    p.add_argument("--resume")
    p.add_argument("--val-every", type=int, default=2)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p = subs.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tumor-threshold", type=float, default=0.5)
    p.add_argument("--tta", action="store_true")
    p.add_argument("--min-tumor-mm3", type=float, default=0)
    p.add_argument("--surfaces", action="store_true")
    p.add_argument("--final-test", action="store_true")
    p.add_argument("--save-predictions", action="store_true")
    p.add_argument("--source-root", help="Relocated Task03_Liver root; file hashes must match the frozen manifest")
    p = subs.add_parser("predict")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tumor-threshold", type=float, default=None)
    p.add_argument("--tta", action=argparse.BooleanOptionalAction, default=None)
    p = subs.add_parser("smoke", help="Synthetic learning/checkpoint check; does not measure medical accuracy")
    p.add_argument("--output", default="runs/smoke")
    p.add_argument("--steps", type=int, default=20)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "download":
        from .download import download_msd
        print(download_msd(**args))
    elif command == "prepare":
        from .data import prepare
        print(prepare(**args))
    elif command == "train":
        from .train import train
        args["manifest_path"] = args.pop("manifest")
        args["pretrained"] = not args.pop("no_pretrained")
        train(**args)
    elif command == "evaluate":
        from .inference import evaluate
        args["manifest_path"] = args.pop("manifest")
        print(json.dumps(evaluate(**args), indent=2))
    elif command == "predict":
        from .inference import predict_file
        _, _, report = predict_file(**args)
        print(json.dumps(report, indent=2))
    elif command == "smoke":
        from .smoke import smoke
        smoke(**args)


if __name__ == "__main__":
    main()
