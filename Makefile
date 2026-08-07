.PHONY: setup demo run test

setup:
	python3 -m venv .venv
	.venv/bin/python -m pip install -r requirements-dev.txt

demo:
	.venv/bin/neraium-trading bootstrap

run:
	.venv/bin/neraium-trading serve

test:
	.venv/bin/python -m pytest -q
