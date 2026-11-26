.PHONY: setup

PYTHON ?= python3.14

setup:
	$(PYTHON) -m venv --clear .venv
	.venv/bin/pip install -r requirements.txt
	.venv/bin/python model/train.py
	.venv/bin/python model/train_regression.py
