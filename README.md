# Finance ML Project — Fraud & Credit Risk starter

This project is a production-minded starter scaffold for **financial ML** (fraud detection / credit scoring).
It contains:
- clear project structure
- data download helpers (Kaggle)
- robust preprocessing & feature engineering (pipelines)
- training, evaluation & model serialization
- a minimal FastAPI app for serving predictions
- tests, CI example, Dockerfile and Makefile

**Important**: follow the README sections `Download data` and `Run` to configure credentials (Kaggle API, .env file).

## Suggested public datasets (Kaggle)
- Credit Card Fraud Detection (mlg-ulb/creditcardfraud) — imbalanced transaction dataset.
- Home Credit Default Risk (home-credit-default-risk) — multi-table credit scoring.
- PaySim synthetic transactions (ealaxi/paysim1) — synthetic mobile-money transactions.
- IEEE-CIS Fraud Detection (ieee-fraud-detection) — large, feature-rich competition dataset.
- Default of Credit Card Clients (UCI) — classic credit default dataset.

(Use the Kaggle API or download manually.)

## Quickstart (local)
1. Create a Python 3.10 venv:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Configure Kaggle credentials: put `kaggle.json` in `~/.kaggle/` or set env vars `KAGGLE_USERNAME` and `KAGGLE_KEY`.
3. Download datasets (example):
   ```bash
   python src/data/make_dataset.py --dataset mlg-ulb/creditcardfraud --out data/raw/creditcard
   ```
4. Build features, train:
   ```bash
   python src/features/build_features.py --input data/raw/creditcard/creditcard.csv --out data/processed/creditcard.parquet
   python src/models/train.py --input data/processed/creditcard.parquet --out models/
   ```
5. Serve:
   ```bash
   uvicorn src.deploy.app:app --host 0.0.0.0 --port 8000
   ```

## Project layout
- `data/` raw and processed data
- `src/` source code (data, features, models, deploy, utils)
- `notebooks/` exploratory work
- `tests/` unit tests
- `infra/` docker / compose examples
- `ci/` example CI workflow
