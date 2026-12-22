"""Project configuration and paths for local and Kaggle execution."""

from pathlib import Path

IS_KAGGLE = Path("/kaggle/input/amex-default-prediction").exists()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = (
    Path("/kaggle/input/amex-default-prediction")
    if IS_KAGGLE
    else PROJECT_ROOT / "data"
)
OUTPUT_DIR = Path("/kaggle/working") if IS_KAGGLE else PROJECT_ROOT / "outputs"

TRAIN_PARQUET = DATA_DIR / "train.parquet"
TRAIN_LABELS_CSV = DATA_DIR / "train_labels.csv"
SAMPLE_PARQUET = DATA_DIR / "sample_50k.parquet"
SAMPLE_LABELS_CSV = DATA_DIR / "sample_50k_labels.csv"

RANDOM_SEED = 42
SAMPLE_N_CUSTOMERS = 50_000
N_FOLDS = 5
NEG_CLASS_WEIGHT = 20.0
DEFAULT_RATE_TOP_PCT = 0.04

CATEGORICAL_FEATURES = [
    "B_30",
    "B_38",
    "D_114",
    "D_116",
    "D_117",
    "D_120",
    "D_126",
    "D_63",
    "D_64",
    "D_66",
    "D_68",
]
