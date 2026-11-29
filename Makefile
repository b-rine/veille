.PHONY: setup

PYTHON ?= python3.14

setup:
	$(PYTHON) -m venv --clear .venv
	.venv/bin/pip install -r requirements/base.txt
	.venv/bin/python training/train.py
	.venv/bin/python training/train_regression.py
