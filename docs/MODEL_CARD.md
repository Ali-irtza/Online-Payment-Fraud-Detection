# Model card: PaySim two-feature transaction review

**Author:** Ali Irtza. **Scope:** educational portfolio demonstration. **Evaluation date:** December 27, 2026. **Version:** the checksummed artifacts committed alongside this file.

## Intended use and exclusions

Explore tabular fraud classification, severe class imbalance, temporal evaluation and browser deployment. Use synthetic transactions. Do not use the model to approve or block payments, identify criminals, decide access to financial services, or assess a real person's behavior. It has not been validated on real banking data. No demographic fairness or real-world safety claim is made.

## Source and feature availability

[PaySim v2](https://www.kaggle.com/datasets/ealaxi/paysim1), by Edgar Lopez-Rojas, contains 6,362,620 simulated mobile-money transactions and 8,213 fraudulent transactions. Kaggle publisher metadata lists CC BY-SA 4.0. Full attribution, the source CSV SHA-256 and download instructions are in `data/README.md`.

Inputs are transaction `type` (five known categories) and nonnegative finite `amount`. They are plausible decision-time inputs in this simulation. The four balance columns are excluded because the publisher warns that transactions detected as fraud are cancelled and those columns must not be used for fraud detection. Account IDs, the existing fraud flag and labels are excluded. The simulated hour (`step`) defines the split and is not an input.

The UI accepts amounts from 0 to 100,000,000, with an explicit warning above the training maximum of 92,445,516.64. Values inside that range can still be unfamiliar; the warning is a simple range check, not comprehensive out-of-distribution detection. The currency is not identified by the source; the UI does not imply USD or PKR.

## Training and selection

All rows are used, with natural class prevalence. No feature-based deduplication, class sampling, SMOTE or target encoding. Partition boundaries are whole simulated hours, chosen from unlabeled step counts:

| Partition | Hours | Rows | Fraud | Fraud rate |
| --- | --- | ---: | ---: | ---: |
| Training | 1–281 | 3,820,599 | 3,193 | 0.08357% |
| Validation | 282–355 | 1,293,285 | 770 | 0.05954% |
| Test | 356–743 | 1,248,736 | 4,250 | 0.34034% |

One-hot encoding and amount log1p/scaling belong to the fitted pipeline. A logistic regression baseline is compared with histogram gradient boosting. Both are trained on training rows only; neither uses class weighting. The highest **validation average precision** chooses the model. The threshold maximizes **validation F1**, choosing the highest threshold on a tie. The pipeline is not refitted on validation or test rows.

| Validation candidate | Average precision | F1 at its validation-selected threshold |
| --- | ---: | ---: |
| Logistic regression | 0.003126 | 0.009159 |
| Histogram gradient boosting | 0.164237 | 0.254791 |

Selected model: `HistGradientBoostingClassifier`, 80 iterations, 15 maximum leaves, 128 maximum bins, learning rate 0.1, L2 regularization 1.0, `early_stopping=False`, `random_state=42`. No post-hoc hyperparameter search was performed against the test results.

## Final test evaluation

At the frozen threshold **0.32091683220796896**:

| Metric | Value |
| --- | ---: |
| Fraud precision | 0.962517 |
| Fraud recall | **0.169176** |
| Fraud F1 | 0.287773 |
| Average precision | 0.226365 |
| ROC AUC | 0.921467 |
| Review rate | 0.05982% |
| True positives / false negatives | 719 / **3,531** |
| False positives / true negatives | 28 / 1,244,458 |

An all-normal baseline achieves 99.6597% accuracy with zero fraud recall. The model's 99.7150% accuracy is therefore not sufficient evidence of utility. Its review suggestions are relatively precise on this simulation but **83.08% of test fraud is missed**. The threshold is a validation F1 choice, not an agreed financial cost/review-capacity policy. Average precision is computed from the entire test score vector; the plotted curve uses sampled points for display and does not redefine AP.

## Limitations and risks

- Synthetic simulator behavior may be easier or very different from real fraud. Neither the absolute scores nor rankings are validated outside PaySim.
- Two features cannot represent account history, behavioral changes, device context or relationships. Most fraud is not flagged at the chosen threshold.
- Class prevalence changes markedly across the time periods. A single chronological holdout does not establish robustness across seasons, countries, products or independent simulator runs.
- Accounts may recur across periods in the simulation. This is a temporal transaction holdout, not a claim of disjoint customer populations. No IDs enter the model.
- Predictions are **not calibrated probabilities**. The small apparent risk score cannot be interpreted as a quantified financial-loss estimate.
- No confidence intervals, drift monitoring, demographic fairness audit, cost-sensitive threshold study or live feedback pipeline are implemented.
- An existing fraud flag and cancellation-affected balances would distort the intended prediction task; excluding them lowers apparent performance relative to the historical notebook. The two evaluations are not comparable.

## Runtime and reproducibility

`artifacts/metrics.json` records the exact source hash, saved-model hash, fitted package versions, thresholds and counts. Training is offline. The browser consumes a plain JSON export, never joblib or a user-uploaded model. The exporter intentionally uses the pinned scikit-learn internals; parity tests compare random and boundary-adjacent inputs with scikit-learn predictions and review decisions.

There are no third-party scripts, analytics or external inference requests in the static app. Uploaded CSV bytes are read in browser memory and discarded on reload; the host still receives ordinary page/asset requests and can retain technical logs. Users should only provide synthetic data.

Code uses the MIT license. The PaySim-derived model artifacts and numeric browser export use CC BY-SA 4.0 with the original dataset attribution; see `artifacts/LICENSE.md`.
