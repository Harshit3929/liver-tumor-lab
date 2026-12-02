from pathlib import Path

import pytest

from liver_tumor.delivery import example_path, included_examples


def test_manifest_paths_cannot_escape_project(tmp_path):
    example = {"files": {"ct": {"path": "../outside.nii.gz"}}}
    with pytest.raises(ValueError, match="inside the project"):
        example_path(tmp_path, example, "ct")


def test_source_only_checkout_has_no_required_demo_data(tmp_path):
    assert included_examples(tmp_path) == []
