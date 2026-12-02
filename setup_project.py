"""Fresh-machine CPU setup; existing working environments are reused."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import venv


def main():
    if sys.version_info < (3, 11):
        raise SystemExit("Install Python 3.11 or newer, then run setup_project.py again.")
    root = Path(__file__).resolve().parent
    environment = root / ".venv"
    if not environment.exists():
        venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not python.is_file():
        raise SystemExit("Existing .venv is incomplete. Choose a clean extracted project folder and retry.")

    def run(*args):
        subprocess.run([str(python), *args], cwd=root, check=True)

    try:
        run("-m", "pip", "install", "--upgrade", "pip")
        # Official PyTorch CPU wheel index. No GPU/torchvision needed to run the model.
        run("-m", "pip", "install", "torch>=2.3,<3", "--index-url", "https://download.pytorch.org/whl/cpu")
        run("-m", "pip", "install", "-e", ".[app,dev]")
        run("fetch_models.py")
        run("-c", "import torch,nibabel,fastapi,uvicorn; print('Ready:',torch.__version__,'CUDA:',torch.cuda.is_available())")
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"Setup stopped at an unsuccessful install (exit {exc.returncode}). "
                         "Check internet access and the error above, then rerun setup.") from exc


if __name__ == "__main__":
    main()
