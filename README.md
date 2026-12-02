# Liver Tumor Lab

Liver Tumor Lab is a local research app for visualizing liver and tumor segmentation in abdominal CT. It includes a three-plane and cine viewer, prediction and expert-reference overlays, volume measurements, and exports. The frozen V2 model runs locally on CPU or compatible CUDA. The app is intended for research use.

## Run on Windows

1. Clone this repository or download and extract its ZIP.
2. Install Python 3.11 or newer and run **SETUP_WINDOWS.cmd**. Setup installs dependencies and downloads about 597 MB of verified model files from the [GitHub Release](https://github.com/Harshit3929/liver-tumor-lab/releases/tag/v0.1.0).
3. Run **START_PROJECT.cmd** and open http://127.0.0.1:8000.
4. Open **Scan workspace** to explore either public CT and its saved prediction. Choose **Run segmentation** for a fresh prediction, or upload your own orthogonal 3D NIfTI CT with millimeter spatial units.

The website binds to loopback. Uploaded scans and generated predictions stay on the computer under the ignored runs/web directory. Setup and local inference require no API key or account.

## Run from a terminal

On Windows, use these commands from the project folder.

    python setup_project.py
    .venv\Scripts\python.exe run_website.py

On macOS or Linux, use these commands from the project folder.

    python3 -m venv .venv
    .venv/bin/python -m pip install -e '.[app,dev]'
    .venv/bin/python fetch_models.py
    .venv/bin/python run_website.py

If a model download is interrupted, rerun setup or run python fetch_models.py. The downloader checks the model files against the published SHA-256 fingerprints. Both demo scans and their saved predictions are included in the checkout and can be viewed before the model download finishes.

## Results and training

- [Model card](MODEL_CARD.md) and [external evaluation](docs/results/CRLM_V2/REVIEW.md)
- [Website walkthrough](output/pdf/PROJECT_GUIDE.pdf) and [research report](output/pdf/PROJECT_REPORT.pdf)
- [Training runbook](docs/KAGGLE_RUNBOOK.md) and [initial training notebook](notebooks/kaggle_train.ipynb)
- [Data and software attribution](ATTRIBUTION.md)

Run python -m pytest -q in the project environment to verify the implementation. Optional DICOM tests use the external dependency group.
