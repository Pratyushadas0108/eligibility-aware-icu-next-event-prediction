"""Execute repository notebooks in artifact-free mode without persisting outputs."""
import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    os.environ.pop("ICU_ARTIFACT_DIR", None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    names = (
        "01_evidence_and_synthetic_checks.ipynb",
        "02_authorized_v4_inference.ipynb",
        "03_authorized_nine_model_comparison.ipynb",
        "04_researcher_input_to_prediction.ipynb",
    )
    for name in names:
        nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
        NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
        if name.startswith(("02_", "03_")):
            stream = "\n".join(str(o.get("text", "")) for c in nb.cells for o in c.get("outputs", []) if o.get("output_type") == "stream")
            if "SKIP trained inference" not in stream:
                raise RuntimeError(f"Expected no-artifact skip path: {name}")
        print(f"PASS artifact-free: {name}")
    print("4/4 artifact-free notebooks passed; no trained-checkpoint execution claimed")


if __name__ == "__main__":
    main()
