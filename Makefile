.PHONY: run test bench docker setup

PY := .venv/bin/python

# One-command execution from a fresh clone: creates the venv and installs
# the pinned dependencies on first use, then runs the full pipeline
# (simulate -> quote -> evaluate) on sample evaluation data.
$(PY):
	python3 -m venv .venv
	$(PY) -m pip install -q -e ".[test]"

setup: $(PY)

run: $(PY)
	$(PY) -m src

test: $(PY)
	$(PY) -m pytest -q

bench: $(PY)
	$(PY) -m src.evaluate

docker:
	docker build -t yubi-challenge . && docker run --rm yubi-challenge
