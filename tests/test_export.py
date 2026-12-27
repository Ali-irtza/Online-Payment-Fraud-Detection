import json
import subprocess

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fraud.core import ROOT, TYPES, load_artifact


def test_browser_export_matches_sklearn_including_tree_boundaries():
    model, meta = load_artifact()
    exported = json.loads((ROOT / "web/model.json").read_text())
    assert exported["source_artifact_sha256"] == meta["artifact_sha256"]
    rng = np.random.default_rng(42)
    amounts = list(np.expm1(rng.uniform(0, np.log1p(100_000_000), 1000))) + [0, 100_000_000]
    # Check both sides of every numeric amount split as well as broad random inputs.
    for tree in exported["trees"]:
        for _, feature, boundary, _, _, leaf in tree:
            if not leaf and feature == 5:
                amount = np.expm1(boundary * exported["amount_log_scale"] + exported["amount_log_mean"])
                amounts.extend([max(0, amount - 0.0001), min(100_000_000, amount + 0.0001)])
    frame = pd.DataFrame({"type": [TYPES[i % 5] for i in range(len(amounts))], "amount": amounts})
    with threadpool_limits(limits=2):
        expected = model.predict_proba(frame)[:, 1]
    script = """
    import fs from 'node:fs';
    import {predict} from './web/model.mjs';
    const model=JSON.parse(fs.readFileSync('./web/model.json'));
    const data=JSON.parse(fs.readFileSync(0,'utf8'));
    console.log(JSON.stringify(data.map(r=>predict(model,r.type,r.amount).model_score)));
    """
    result = subprocess.run(["node", "--input-type=module", "-e", script],
                            input=frame.to_json(orient="records", double_precision=15),
                            text=True, capture_output=True, cwd=ROOT, check=True)
    actual = np.array(json.loads(result.stdout))
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert np.array_equal(actual >= meta["threshold"], expected >= meta["threshold"])
