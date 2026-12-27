"""Shared input contract, model construction and trusted artifact loading."""
import csv
import hashlib
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["type", "amount"]
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
MAX_AMOUNT = 100_000_000
MAX_ROWS = 5_000
MAX_BYTES = 1_000_000


def validate_transactions(frame):
    """Accept exactly the two public features; never silently coerce bad rows."""
    if list(frame.columns) != FEATURES:
        raise ValueError("CSV columns must be exactly: type,amount (in that order).")
    if not 1 <= len(frame) <= MAX_ROWS:
        raise ValueError(f"Provide between 1 and {MAX_ROWS:,} transactions.")
    if frame.isna().any().any():
        raise ValueError("Every row needs a transaction type and amount.")
    if not frame["type"].isin(TYPES).all():
        raise ValueError("Unknown type. Use CASH_IN, CASH_OUT, DEBIT, PAYMENT or TRANSFER.")
    if frame["amount"].map(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("Amounts must be numbers, not booleans.")
    try:
        values = pd.to_numeric(frame["amount"], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Amounts must be finite numbers.") from exc
    if not np.isfinite(values).all() or (values < 0).any() or (values > MAX_AMOUNT).any():
        raise ValueError("Amounts must be finite numbers from 0 to 100,000,000.")
    return pd.DataFrame({"type": frame["type"].to_numpy(), "amount": values})


def read_csv(payload):
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Upload a nonempty UTF-8 CSV of at most 1 MB.")
    try:
        text = payload.decode("utf-8-sig")
        rows = list(csv.reader(io.StringIO(text), strict=True))
    except (UnicodeDecodeError, csv.Error) as exc:
        raise ValueError("Could not read this file as UTF-8 CSV.") from exc
    if not rows or rows[0] != FEATURES:
        raise ValueError("CSV columns must be exactly: type,amount (in that order).")
    if any(len(row) != 2 for row in rows[1:]):
        raise ValueError("Each CSV row must contain exactly two fields.")
    return validate_transactions(pd.DataFrame(rows[1:], columns=FEATURES))


def make_model(name):
    transform = ColumnTransformer([
        ("type", OneHotEncoder(categories=[TYPES], handle_unknown="error", sparse_output=False), ["type"]),
        ("amount", Pipeline([("log", FunctionTransformer(np.log1p)), ("scale", StandardScaler())]), ["amount"]),
    ])
    if name == "logistic_regression":
        estimator = LogisticRegression(max_iter=300, random_state=42)
    elif name == "hist_gradient_boosting":
        estimator = HistGradientBoostingClassifier(
            max_iter=80, max_leaf_nodes=15, max_bins=128,
            learning_rate=0.1, l2_regularization=1.0,
            early_stopping=False, random_state=42,
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    return Pipeline([("features", transform), ("classifier", estimator)])


def load_artifact(directory=None):
    """Only load the checked-in artifact. User-supplied models are never accepted.

    The checksum detects corruption, not malicious replacement of the repository.
    Pickle/joblib files require a trusted source and matching package versions.
    """
    directory = Path(directory) if directory else ROOT / "artifacts"
    metadata = json.loads((directory / "metrics.json").read_text())
    path = directory / "model.joblib"
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata["artifact_sha256"]:
        raise ValueError("Model checksum mismatch. Restore the repository artifact.")
    return joblib.load(path), metadata


def score_transactions(model, metadata, frame):
    clean = validate_transactions(frame)
    with threadpool_limits(limits=2):
        scores = model.predict_proba(clean)[:, 1]
    result = clean.copy()
    result["model_score"] = scores
    result["review_suggested"] = scores >= metadata["threshold"]
    result["outside_training_amount_range"] = (
        (clean.amount < metadata["training_amount_range"][0])
        | (clean.amount > metadata["training_amount_range"][1])
    )
    return result
