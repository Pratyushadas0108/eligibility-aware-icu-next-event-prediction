# Installation and execution

## CPU-only synthetic workflow

The latest local synthetic checks used Python 3.13.5 and the pinned versions in `requirements-local-tested.txt`; the torch build was 2.10.0+cpu. These are observed versions, not an original clinical-training lockfile. Python 3.13 is the recommended starting point. A fresh network installation and different platforms are not yet certified.

Clone the repository using your authorized GitHub access. Keep the environment and downloaded research artifacts outside the checkout; the privacy screen walks the checkout recursively.

Linux/macOS:

```bash
python3.13 -m venv ../icu-research-env
source ../icu-research-env/bin/activate
python -m pip install --upgrade pip
# Linux x86-64 CPU PyTorch (use the official platform-specific wheel on other platforms):
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-local-tested.txt
python -m pip check
```

Windows PowerShell: create the environment using `py -3.13 -m venv ../icu-research-env`, then activate `../icu-research-env/Scripts/Activate.ps1`. Install the official CPU PyTorch wheel for your platform and the same requirements. On macOS, consult the official [PyTorch installation instructions](https://pytorch.org/get-started/locally/) rather than assuming the Linux wheel is suitable.

From the checkout root:

```bash
python scripts/verify_package.py
python scripts/phase7_screen.py
python -m pytest -q
python scripts/run_synthetic_notebooks.py
python -m notebook notebooks/04_researcher_input_to_prediction.ipynb
```

The notebook runner executes four notebooks in memory, removes `ICU_ARTIFACT_DIR` from its process environment and does not save executed cells. Notebooks 02 and 03 take their explicit no-artifact skip paths; notebook 04 runs an actual random-weight V4 synthetic example. This does not constitute trained inference testing. Avoid printing real clinical inputs or saving executed clinical notebooks to Git.

If a CUDA-enabled XGBoost distribution attempts to use CUDA in a CPU environment, create a separate environment and use the CPU-only distribution of a compatible, supported version instead of installing both distributions together. The earlier isolated Phase 8 run used `xgboost-cpu==3.4.1` with a different dependency set; see [its recorded environment](../verification/R06B_final_repository_acceptance.json). A version change requires repeating the synthetic checks, not silently relaxing tolerance.

## Authorized research reproduction

Follow [artifact access](ARTIFACT_ACCESS.md) for exact aliases, hashes, original MOMENT dependencies and access restrictions. Set `ICU_ARTIFACT_DIR` to an authorized external local directory. This is not a download script; the private artifacts and original historical environment must be obtained through approved channels. Refer to [SQL execution order](SQL_EXECUTION_ORDER.md) before rendering historical SQL. No fresh raw-data or end-to-end training reproduction is guaranteed.

## Continuous integration

The [synthetic CI workflow](../.github/workflows/synthetic-checks.yml) is designed for an isolated Linux CPU runner with read-only repository permissions and no clinical artifacts. A passing run checks installation, package integrity, the existing privacy screen, pytest and artifact-free notebook execution. It does not authorize public disclosure. Remote execution status is separate from local acceptance.
