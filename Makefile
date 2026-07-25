.PHONY: install train serve test ui score

install:
	pip install -r requirements.txt

train:
	PYTHONPATH=. python -m scripts.train

serve:
	MLFLOW_TRACKING_URI=sqlite:///mlflow.db PYTHONPATH=. uvicorn service.main:app --reload

ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

test:
	PYTHONPATH=. pytest -q

score:
	PYTHONPATH=. python -m scripts.score_batch --input data/sample_input.csv --output scored.csv
