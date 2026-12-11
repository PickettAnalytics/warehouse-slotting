# Warehouse slotting simulator: pipeline entry points.
#
#   make data       Download the UCI Online Retail II zip and check its SHA-256
#   make prepare    Clean invoice lines into pick lines (data/processed/)
#   make simulate   Run every slotting x routing x batching scenario (outputs/)
#   make export     Write outputs/results.json for the project page
#   make all        data -> prepare -> simulate -> export
#   make pytest     Run the test suite (synthetic data, no download needed)
#   make lint       Ruff on src/, tests/ and scripts/
#   make check-page PAGE=path/to/index.html   Check page numbers against results.json
#
# Override PYTHON on the command line if needed, e.g. make all PYTHON=.venv/Scripts/python

PYTHON ?= python
RUN_PY := PYTHONPATH=src $(PYTHON)

.PHONY: data prepare simulate export all pytest test lint check-page

data:
	$(RUN_PY) -m slotting data

prepare:
	$(RUN_PY) -m slotting prepare

simulate:
	$(RUN_PY) -m slotting simulate

export:
	$(RUN_PY) -m slotting export

all: data prepare simulate export

pytest:
	$(PYTHON) -m pytest

test: pytest

lint:
	$(PYTHON) -m ruff check src tests scripts

check-page:
	$(PYTHON) scripts/check_page.py $(PAGE) outputs/results.json
