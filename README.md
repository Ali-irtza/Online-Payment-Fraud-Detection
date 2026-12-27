# Payment Fraud Explorer

**A reproducible tabular ML case study: train on earlier PaySim transactions, choose a review threshold on validation data, and show the results—including missed fraud—on a later test period.**

[![Tests](https://github.com/Ali-irtza/Online-Payment-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ali-irtza/Online-Payment-Fraud-Detection/actions/workflows/ci.yml)

Built by **Ali Irtza** · Python · pandas · scikit-learn · JavaScript · browser inference

**[Open the live demo →](https://payment-fraud-explorer.vercel.app/)** · [Model card](docs/MODEL_CARD.md) · [Training source & attribution](data/README.md)

![Payment Fraud Explorer desktop interface](docs/demo-desktop.png)

## Try it

The demo supports individual transactions and synthetic CSV batches. Inference runs entirely in the visitor's browser using an exported, trained model. No account, API key, database or paid inference provider is required. CSV contents are not uploaded by this application.

```bash
# Node.js 22+; no third-party JavaScript dependencies
npm ci --ignore-scripts
npm test
npm run build
python -m http.server 8000 --directory dist
# Open http://localhost:8000
```

Try **PAYMENT / 250** and **CASH_OUT / 5000000**, or download the example CSV from the app. These are manually written, unlabeled examples, not performance evidence. Inputs are limited to transaction type and amount. CSV files require exactly `type,amount`, with at most 5,000 rows / 1 MB. Results can be downloaded as CSV.

## The result accuracy hides

Only **0.129%** of the full source dataset is labeled fraud. An apparently impressive accuracy number can therefore hide a model that catches very little fraud. This project makes fraud precision, recall, F1, average precision and confusion counts visible.

The fixed, validation-selected threshold is **0.3209168322**. The final test contains **1,248,736 transactions**, including **4,250 fraud cases**. It keeps its natural fraud prevalence of **0.3403%**, which differs from earlier periods.

| Held-out test metric | Histogram gradient boosting | All-normal baseline |
| --- | ---: | ---: |
| Fraud precision | 96.25% | 0% |
| Fraud recall | **16.92%** | 0% |
| Fraud F1 | 0.288 | 0 |
| Average precision | 0.2264 | 0.0034 |
| Accuracy, for context | 99.715% | 99.660% |
| Fraud caught / missed | 719 / **3,531** | 0 / 4,250 |
| False alerts | 28 | 0 |

**Interpretation:** the model produces a small, relatively precise review queue, but misses **83.08% of fraud** at this threshold. It is an educational review demo, with no evidence of fitness for real payment decisions. A model score is an **uncalibrated ranking signal**, not a verified fraud probability. Lower scores do not establish safety.

Full machine-readable metrics, model parameters, partition counts, package versions and data/model checksums are in [artifacts/metrics.json](artifacts/metrics.json). See the [model card](docs/MODEL_CARD.md) for limitations.

## Why the pipeline changed

The original project was a notebook reading a missing `Fraud.csv` file. It trained a five-neighbor KNN model on millions of rows, displayed historical accuracy and had no deployable model or application. This version keeps the notebook as a historical artifact and adds a reproducible, tested workflow.

| Original issue | Change and reason |
| --- | --- |
| All four balance columns were used | Removed them following the **dataset publisher's explicit warning** about cancelled fraud transactions |
| Existing `isFlaggedFraud` rule was used as an input | Removed it; the demo should learn from transaction inputs rather than another detector's flag |
| Useful transaction type was dropped | Included `type` alongside `amount` |
| Random split mixed earlier and later hours | Whole-hour chronological train / validation / test split |
| Accuracy dominated the interpretation | Added fraud precision, recall, F1, AP, confusion counts and an all-normal baseline |
| KNN had no portable saved pipeline | Compared logistic regression with compact histogram gradient boosting; bundled the fitted preprocessing and model |
| `drop_duplicates()` was not assigned, so changed nothing | No misleading deduplication claim; all rows are retained, since identical input values can describe distinct transactions |
| No repeatable app, tests or input contract | Added local browser inference, bounded CSV validation, result export, parity tests and CI |
| `Project.pptx` contained only two newline bytes | Removed the invalid placeholder |

The original scaler was fitted on training data before transforming the test set; **that part was correct**. The historical notebook's metrics are not directly comparable with the new metrics because both the input features and evaluation protocol changed.

## Train and reproduce

Use **Python 3.11 or 3.12**, Node.js 22+, and the pinned dependencies. Training runs locally; the deployed demo never trains or downloads the source dataset at startup.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt

python -m scripts.download_data
python -m scripts.train --data data/paysim.csv
python -m scripts.export_web
python -m pytest -q
npm test
npm run build
```

The download is approximately 178 MiB, with a 471 MiB extracted CSV. Training uses several GB of RAM and all 6,362,620 rows, without over/undersampling. It fixes `random_state=42` and limits numerical threads. Results may have tiny floating-point differences across platforms; exact metadata and package versions are recorded. See [data provenance and manual download fallback](data/README.md).

| Partition | Simulated hours (`step`) | Rows | Fraud |
| --- | --- | ---: | ---: |
| Train | 1–281 | 3,820,599 | 3,193 |
| Validation | 282–355 | 1,293,285 | 770 |
| Test | 356–743 | 1,248,736 | 4,250 |

Cutoffs were chosen from unlabeled step counts, approximately 60/20/20 by row count, keeping complete hours together. Preprocessing is fitted on training rows only. Candidate model selection uses **validation average precision**, and the review threshold uses **validation F1** (highest threshold breaks ties). Model and threshold are frozen before test evaluation. There is no test-set tuning or random internal early-stopping split.

The classifier receives **only `type` and `amount`**, one-hot encoding type and applying log1p plus scaling to amount. Account identifiers, balances, `isFlaggedFraud` and the target are excluded. `step` is used only to partition data. This conservative feature set explains some of the limited fraud coverage.

## Deployment and tests

`npm run build` produces a static `dist/` folder: HTML, CSS, JavaScript, numeric model trees, evaluation metrics and the example CSV. It has no runtime server and no third-party browser requests. The browser reproduces the Python pipeline's preprocessing, tree traversal and sigmoid. Export is intentionally tied to scikit-learn 1.8.0 and checked against Python predictions, including values near tree boundaries.

The live site uses **Vercel Hobby**, with the static build and browser security headers configured in `vercel.json`. It uses the included domain and no paid add-ons. Free hosts have usage limits and can suspend access; this project does not promise unlimited free hosting. Render was attempted but required payment information; no Render service was created.

GitHub Actions runs Python tests on 3.11 and 3.12, JavaScript tests and the static build. Checks cover input bounds, CSV schema/quoting/size/rows, output export, time partition boundaries, threshold behavior, artifact corruption, evaluation counts and Python/browser prediction parity. Browser smoke checks cover single prediction, both illustrative examples, valid/invalid CSV uploads, download contents and mobile layout.

To repeat the optional browser checks, install `requirements-browser.txt`, run `python -m playwright install chromium`, then run `python -m scripts.smoke_browser` after building the app. The script starts a temporary local server automatically. Set `BASE_URL` to check an already running or deployed site instead. It also verifies that prediction and CSV processing make no network requests. Set `BROWSER_EXECUTABLE` to use an existing Chromium installation if needed.

## Repository map

| Path | Purpose |
| --- | --- |
| `fraud/` | Shared Python validation, pipeline and evaluation functions |
| `scripts/train.py` | Full chronological training and evaluation |
| `scripts/download_data.py` | Publisher download with CSV checksum verification |
| `scripts/export_web.py` | Trusted Python model → numeric browser trees |
| `scripts/build.mjs` | Static production build, using Node built-ins only |
| `web/` | Responsive UI, CSV handling and browser inference |
| `artifacts/` | Fitted Python model, metrics and artifact license |
| `tests/`, `web/tests/` | Python / JavaScript tests |
| `notebooks/original_analysis.ipynb` | Unmodified historical notebook and its old outputs |
| `docs/` | Model card and deployment details |

Load the checked-in joblib artifact only from a trusted checkout; pickle-based model files can execute code. The browser export is plain numeric JSON. The checksum detects corruption, not malicious replacement of the repository itself. The app does not accept uploaded model files.

## Attribution and next work

PaySim v2 is published by **Edgar Lopez-Rojas**, listed as **CC BY-SA 4.0** on Kaggle. Cite E. A. Lopez-Rojas, A. Elmir and S. Axelsson, *PaySim: A financial mobile money simulator for fraud detection*, EMSS, 2016. See [data attribution](data/README.md) and the [derived artifact license](artifacts/LICENSE.md); project code is MIT licensed.

Useful next research would add legitimate decision-time account history, assess calibrated scores and review-budget/cost trade-offs, use multiple rolling time splits, and validate against separately governed real-world data. Those improvements are **not implemented or claimed** here.
