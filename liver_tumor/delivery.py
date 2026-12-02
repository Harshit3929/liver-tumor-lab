"""Presentation helpers kept separate from the frozen evaluated inference code."""
from __future__ import annotations

from pathlib import Path

from .utils import json_read
from .volume import load_label, load_volume


def included_examples(root):
    path = Path(root) / "samples/manifest.json"
    return json_read(path)["examples"] if path.is_file() else []


def example_path(root, example, key):
    root = Path(root).resolve()
    path = (root / example["files"][key]["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Example path must stay inside the project")
    return path


def load_example(root, example):
    volume = load_volume(example_path(root, example, "ct"))
    prediction = load_label(example_path(root, example, "prediction"), volume)
    reference = load_label(example_path(root, example, "reference"), volume)
    return volume, prediction, reference, json_read(example_path(root, example, "measurements"))
