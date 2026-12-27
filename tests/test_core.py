import json
import shutil

import numpy as np
import pandas as pd
import pytest

from fraud.core import ROOT, load_artifact, read_csv, score_transactions, validate_transactions
from fraud.training import select_threshold, temporal_split


@pytest.mark.parametrize("value", [-1, np.nan, np.inf, 100_000_001, True, "oops"])
def test_reject_invalid_amounts(value):
    with pytest.raises(ValueError):
        validate_transactions(pd.DataFrame({"type": ["TRANSFER"], "amount": [value]}))


@pytest.mark.parametrize("payload", [
    b"", b"type,amount\n", b"type,amount\nHACK,10", b"type,amount\nPAYMENT,",
    b"type,amount\nPAYMENT,10,extra", b"type,type\nPAYMENT,10", b"\xff",
    b"type,amount,nameOrig\nPAYMENT,10,private", b"type,amount\n=FORMULA(),10",
    b"x" * 1_000_001,
])
def test_reject_invalid_csv(payload):
    with pytest.raises(ValueError):
        read_csv(payload)


def test_rows_limit():
    with pytest.raises(ValueError):
        read_csv(b"type,amount\n" + b"PAYMENT,10\n" * 5001)


def test_csv_bom_and_examples():
    frame = read_csv(b"\xef\xbb\xbftype,amount\nPAYMENT,10.50\nTRANSFER,0")
    assert frame.amount.tolist() == [10.5, 0]
    assert len(read_csv((ROOT / "data/example_transactions.csv").read_bytes())) == 5


def test_split_never_shares_an_hour():
    frame = pd.DataFrame({"step": [281, 281, 282, 282, 355, 355, 356, 356], "isFraud": [0, 1] * 4})
    train, validation, test = temporal_split(frame)
    assert train.step.max() < validation.step.min() <= validation.step.max() < test.step.min()
    assert sum(map(len, [train, validation, test])) == len(frame)


def test_threshold_uses_validation_f1_and_inclusive_boundary():
    assert select_threshold([0, 1, 0, 1], [0.1, 0.8, 0.2, 0.9]) == 0.8


def test_trusted_model_and_feature_contract():
    model, meta = load_artifact()
    assert list(model.feature_names_in_) == ["type", "amount"]
    assert meta["features"] == ["type", "amount"]
    assert meta["dataset"]["rows"] == 6_362_620
    frame = read_csv((ROOT / "data/example_transactions.csv").read_bytes())
    scored = score_transactions(model, meta, frame)
    assert scored.model_score.between(0, 1).all()
    assert scored.review_suggested.equals(scored.model_score >= meta["threshold"])
    assert len(scored) == len(frame)
    # The same score exactly on the threshold must trigger review.
    altered = {**meta, "threshold": float(scored.model_score.iloc[0])}
    assert score_transactions(model, altered, frame).review_suggested.iloc[0]
    # Prohibited extra features cannot silently affect a prediction.
    with pytest.raises(ValueError):
        score_transactions(model, meta, frame.assign(isFraud=1))


def test_corrupted_artifact_is_rejected_before_deserialization(tmp_path):
    shutil.copy(ROOT / "artifacts/metrics.json", tmp_path)
    (tmp_path / "model.joblib").write_bytes(b"not trusted pickle")
    with pytest.raises(ValueError, match="checksum"):
        load_artifact(tmp_path)


def test_metrics_counts_and_baseline():
    meta = json.loads((ROOT / "artifacts/metrics.json").read_text())
    test = meta["test"]
    tn, fp = test["confusion_matrix"][0]
    fn, tp = test["confusion_matrix"][1]
    assert tn + fp + fn + tp == test["rows"]
    assert fn + tp == test["fraud_rows"]
    assert test["precision"] == pytest.approx(tp / (tp + fp))
    assert test["recall"] == pytest.approx(tp / (tp + fn))
    assert meta["test_all_normal_baseline"]["recall"] == 0
    assert test["average_precision"] > meta["test_all_normal_baseline"]["average_precision"]
