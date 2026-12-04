.PHONY: sample demo-local train-clf train-reg simulator api test

sample:
	python3 -m src.data_generator --rows 2000

demo-local:
	python3 src/local_baseline.py

train-clf:
	python3 -m src.train_classification

train-reg:
	python3 -m src.train_regression

simulator:
	streamlit run app/streamlit_app.py

api:
	uvicorn api.main:app --reload --port 8001

test:
	python3 -m unittest discover -s tests -v
