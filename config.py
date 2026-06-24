"""Central configuration for the churn project.

Every path and column list lives here so the rest of the code stays clean.
If you change the dataset or folder layout, you only edit this file.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Raw dataset file (IBM Telco Customer Churn sample, 7043 rows).
RAW_DATA_FILE = RAW_DATA_DIR / "Telco-Customer-Churn.csv"

# Where the trained pipeline gets saved.
MODEL_FILE = MODELS_DIR / "churn_pipeline.joblib"
METRICS_FILE = REPORTS_DIR / "metrics.json"

# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------
TARGET = "Churn"
ID_COLUMN = "customerID"

# Numeric features.
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
]

# Categorical features (everything else, minus id and target).
CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# ---------------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
