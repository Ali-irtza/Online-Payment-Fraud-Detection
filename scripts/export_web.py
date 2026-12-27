"""Export the pinned sklearn pipeline to auditable numeric trees, not executable pickle.

Uses sklearn 1.8 internals intentionally; parity tests guard the exported format.
Run after training: python -m scripts.export_web
"""
import json

import sklearn

from fraud.core import ROOT, TYPES, load_artifact


def main():
    if sklearn.__version__ != "1.8.0":
        raise RuntimeError("Use scikit-learn 1.8.0 to export this artifact.")
    model, meta = load_artifact()
    prep = model.named_steps["features"]
    classifier = model.named_steps["classifier"]
    scale = prep.named_transformers_["amount"].named_steps["scale"]
    assert prep.named_transformers_["type"].categories_[0].tolist() == TYPES
    trees = []
    for iteration in classifier._predictors:
        assert len(iteration) == 1, "Only binary classification is supported"
        nodes = iteration[0].nodes
        assert not nodes["is_categorical"].any(), "Expected numeric one-hot features"
        trees.append([[float(n["value"]), int(n["feature_idx"]), float(n["num_threshold"]),
                       int(n["left"]), int(n["right"]), bool(n["is_leaf"])] for n in nodes])
    exported = {
        "format": "paysim-hgb-numeric-v1", "types": TYPES,
        "amount_log_mean": float(scale.mean_[0]), "amount_log_scale": float(scale.scale_[0]),
        "baseline": float(classifier._baseline_prediction[0, 0]), "trees": trees,
        "threshold": meta["threshold"], "training_amount_range": meta["training_amount_range"],
        "source_artifact_sha256": meta["artifact_sha256"],
        "attribution": "PaySim v2 by Edgar Lopez-Rojas; derived model by Ali Irtza; CC BY-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
    }
    (ROOT / "web/model.json").write_text(json.dumps(exported, separators=(",", ":"), allow_nan=False) + "\n")
    print("Exported", len(trees), "trees for browser inference.")


if __name__ == "__main__":
    main()
