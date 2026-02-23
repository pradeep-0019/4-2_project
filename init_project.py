# init_project.py
from pathlib import Path

BASE_ROOT = Path("/teamspace/studios/this_studio")
PROJECT_NAME = "telecom-churn-case-study"
PROJECT_DIR = BASE_ROOT / PROJECT_NAME

DIRS = [
    "data/raw",
    "data/processed/full",
    "data/processed/regions",
    "data/features",
    "notebooks",
    "configs",
    "models/full/rnn",
    "models/full/lstm",
    "models/full/gru",
    "models/full/ensemble",
    "models/regions",  # region folders will be created later dynamically
    "reports",
    "reports/confusion_matrices",
    "reports/auc_curves",
    "src/features",
    "src/inference",
    "api",
    "ui",
]

NOTEBOOKS = [
    "01_ingest_split_full_and_regions.ipynb",
    "02_preprocess_encode_scale.ipynb",
    "03_sequence_builder_month6_8_to_predict_9.ipynb",
    "04_train_rnn_full.ipynb",
    "05_train_lstm_full.ipynb",
    "06_train_gru_full.ipynb",
    "07_train_rnn_regions.ipynb",
    "08_train_lstm_regions.ipynb",
    "09_train_gru_regions.ipynb",
    "10_ensemble_full_and_regions.ipynb",
    "11_smote_classweight_experiments.ipynb",
    "12_final_evaluation_and_plots.ipynb",
]

FILES = [
    "README.md",
    "requirements.txt",
    "configs/paths.json",
    "configs/preprocess_config.json",
    "configs/feature_schema.json",
    "api/app.py",
    "ui/streamlit_app.py",
    "src/features/build_features.py",
    "src/features/build_sequences.py",
    "src/features/encoders.py",
    "src/inference/load_model.py",
    "src/inference/predict.py",
]

def touch_if_missing(path: Path, content: str = "") -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

def main():
    # 1) Create project root
    PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    # 2) Create directories
    for d in DIRS:
        (PROJECT_DIR / d).mkdir(parents=True, exist_ok=True)

    # 3) Create placeholder notebooks (empty files)
    nb_dir = PROJECT_DIR / "notebooks"
    for nb in NOTEBOOKS:
        touch_if_missing(nb_dir / nb, content="")  # keep empty for now

    # 4) Create placeholder files (minimal)
    touch_if_missing(PROJECT_DIR / "README.md", content=f"# {PROJECT_NAME}\n")
    touch_if_missing(PROJECT_DIR / "requirements.txt", content="")

    # minimal JSON placeholders
    touch_if_missing(PROJECT_DIR / "configs/paths.json", content="{}\n")
    touch_if_missing(PROJECT_DIR / "configs/preprocess_config.json", content="{}\n")
    touch_if_missing(PROJECT_DIR / "configs/feature_schema.json", content="{}\n")

    # minimal python placeholders
    for f in FILES:
        if f.endswith(".py"):
            touch_if_missing(PROJECT_DIR / f, content="# placeholder\n")

    print(f"✅ Project structure ready at:\n{PROJECT_DIR}")

if __name__ == "__main__":
    main()
