# Data provenance

The training source is **Synthetic Financial Datasets For Fraud Detection (PaySim), version 2**, published by **Edgar Lopez-Rojas** on [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1). The publisher's API metadata was checked on December 27, 2026 and lists **CC BY-SA 4.0**. See the [license](https://creativecommons.org/licenses/by-sa/4.0/).

PaySim simulates mobile-money transactions. These are synthetic records, not a collection of real customers' bank payments. Cite the simulator as:

E. A. Lopez-Rojas, A. Elmir and S. Axelsson. *PaySim: A financial mobile money simulator for fraud detection.* 28th European Modeling and Simulation Symposium (EMSS), Larnaca, Cyprus, 2016.

The publisher warns that cancelled fraud transactions make the four balance columns inappropriate for fraud detection. This project excludes all four. It also excludes account identifiers and `isFlaggedFraud` (an existing business rule). Only `type` and `amount` enter the classifier. `step` defines evaluation periods; `isFraud` is the label.

## Obtain the exact source

Install the project dependencies, then run from the repository root:

```bash
python -m scripts.download_data
python -m scripts.train --data data/paysim.csv
```

The downloader uses the publisher's public Kaggle version-2 download endpoint and verifies the CSV checksum before writing it. If Kaggle changes public access, download version 2 manually from the linked dataset page and pass the CSV path to the training command. No Kaggle credentials are needed by the app. Do not commit tokens or the full dataset.

| Property | Value |
| --- | --- |
| Original filename | `PS_20174392719_1491204439457_log.csv` |
| Rows | 6,362,620 |
| Fraud rows | 8,213 |
| CSV SHA-256 | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |
| Download / extracted size | About 178 MiB / 471 MiB |

All rows are used without oversampling, undersampling or feature-based deduplication. Distinct transactions can legitimately have identical `type,amount` values; dropping those would change the population. No account identifiers are retained in the model artifact.

`example_transactions.csv` contains five manually written, unlabeled illustrative transactions. It is not a validation dataset or evidence for performance. The full dataset is deliberately excluded from Git and is never downloaded at app startup.
