.PHONY: sample demo-local train-clf train-reg test

sample:
	python3 -m src.data_generator --rows 2000

demo-local:
	python3 src/local_baseline.py

train-clf:
	python3 -m src.train_classification

train-reg:
	python3 -m src.train_regression

test:
	python3 -m unittest discover -s tests -v
