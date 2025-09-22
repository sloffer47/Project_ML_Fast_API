.PHONY: setup test train serve lint

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	pytest -q

train:
	python src/models/train.py --input data/processed/sample.parquet --out models/

serve:
	uvicorn src.deploy.app:app --host 0.0.0.0 --port 8000
