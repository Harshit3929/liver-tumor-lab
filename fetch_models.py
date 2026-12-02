"""Download and verify the pinned model weights from the project release."""
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from liver_tumor.utils import json_read, sha256_file


RELEASE = "https://github.com/Harshit3929/liver-tumor-lab/releases/download/v0.1.0"


def fetch_models():
    models = Path(__file__).resolve().parent / "models"
    identities = json_read(models / "model_card.json")["files"]
    for name in ("best.pt", "stage1.pt"):
        checkpoint = models / name
        expected = identities[name]["sha256"]
        if checkpoint.is_file() and sha256_file(checkpoint) == expected:
            continue

        print(f"Downloading {name} from GitHub Releases...", flush=True)
        temporary = None
        try:
            with urlopen(f"{RELEASE}/{name}", timeout=60) as source:
                with NamedTemporaryFile(dir=models, suffix=".part", delete=False) as stream:
                    temporary = Path(stream.name)
                    copyfileobj(source, stream, length=1024 * 1024)
            if sha256_file(temporary) != expected:
                raise ValueError(f"SHA-256 verification failed for {name}.")
            temporary.replace(checkpoint)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        fetch_models()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Model setup stopped: {exc} Rerun to retry.") from exc
