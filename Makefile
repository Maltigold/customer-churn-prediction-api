install:
	pip install -r requirements.txt

train:
	PYTHONPATH=src python -m churn.train

test:
	pytest -q

serve:
	uvicorn app.main:app --reload

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

docker:
	docker build -t churn-api . && docker run -p 8000:8000 churn-api
