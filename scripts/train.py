"""Run from the repository root: python -m scripts.train --data /path/to/PaySim.csv"""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve
from threadpoolctl import threadpool_limits

from fraud.core import FEATURES, ROOT, TYPES, make_model
from fraud.training import EXPECTED_CSV_SHA256, evaluate, select_threshold, temporal_split


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    source_sha = sha256_file(args.data)
    if source_sha != EXPECTED_CSV_SHA256:
        raise ValueError("This reproducible benchmark requires the exact PaySim v2 CSV. See data/README.md.")
    data = pd.read_csv(args.data, usecols=["step", "type", "amount", "isFraud"])
    if (data.isna().any().any() or not data.type.isin(TYPES).all()
            or not data.isFraud.isin([0, 1]).all()
            or not np.isfinite(data.amount).all() or (data.amount < 0).any()
            or not np.isfinite(data.step).all() or (data.step < 1).any()
            or (data.step % 1 != 0).any()):
        raise ValueError("Invalid training data.")
    train, validation, test = temporal_split(data)
    print("Partitions:", [len(x) for x in (train, validation, test)], flush=True)
    candidates, models = {}, {}
    with threadpool_limits(limits=4):
        for name in ["logistic_regression", "hist_gradient_boosting"]:
            model = make_model(name)
            model.fit(train[FEATURES], train.isFraud)
            scores = model.predict_proba(validation[FEATURES])[:, 1]
            threshold = select_threshold(validation.isFraud, scores)
            candidates[name] = {"threshold": threshold, **evaluate(validation.isFraud, scores, threshold)}
            models[name] = model
            print(name, json.dumps(candidates[name]), flush=True)
        # Freeze the model and threshold before touching test labels for evaluation.
        winner = max(candidates, key=lambda name: candidates[name]["average_precision"])
        model = models[winner]
        threshold = candidates[winner]["threshold"]
        test_scores = model.predict_proba(test[FEATURES])[:, 1]
        result = evaluate(test.isFraud, test_scores, threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    model_path = args.output / "model.joblib"
    joblib.dump(model, model_path, compress=3)
    p, r, t = precision_recall_curve(test.isFraud, test_scores)
    # Small display curve; exact AP is computed from every test score above.
    indices = np.unique(np.linspace(0, len(t) - 1, min(160, len(t))).astype(int))
    curve = [{"precision": float(p[i]), "recall": float(r[i]), "threshold": float(t[i])} for i in indices]
    metadata = {
        "schema_version": 1, "model": winner, "features": FEATURES,
        "threshold": threshold, "threshold_policy": "Maximum validation F1; highest threshold breaks ties",
        "model_selection": "Highest validation average precision; no test tuning",
        "dataset": {"name": "PaySim", "owner": "Edgar Lopez-Rojas", "version": 2,
                    "url": "https://www.kaggle.com/datasets/ealaxi/paysim1", "license": "CC BY-SA 4.0",
                    "csv_sha256": source_sha, "rows": len(data),
                    "fraud_rows": int(data.isFraud.sum())},
        "partitions": {name: {"rows": len(part), "fraud_rows": int(part.isFraud.sum()),
                              "step_min": int(part.step.min()), "step_max": int(part.step.max())}
                       for name, part in zip(["train", "validation", "test"], [train, validation, test])},
        "training_amount_range": [float(train.amount.min()), float(train.amount.max())],
        "sampling": "None. All rows, with natural class prevalence, in each time partition.",
        "validation_candidates": candidates, "test": result,
        "test_all_normal_baseline": evaluate(test.isFraud, np.zeros(len(test)), 1.0),
        "test_precision_recall_curve": curve,
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "joblib": joblib.__version__},
        "artifact_sha256": sha256_file(model_path),
    }
    (args.output / "metrics.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("TEST", winner, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
