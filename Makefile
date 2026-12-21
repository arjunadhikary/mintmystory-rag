.PHONY: setup setup-all run test lint ingest-site sync-catalog label label-web eval-retrieval eval-qa eval

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
UVICORN := .venv/bin/uvicorn
RUFF := .venv/bin/ruff

setup:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -e ".[dev]"

setup-all:
	uv venv --python 3.11 .venv
	uv pip install --python .venv/bin/python -e ".[dev,local,postgres]"

run:
	$(UVICORN) mintmystory_rag.api:app --reload --host 0.0.0.0 --port 8000

test:
	$(PYTEST) -v

lint:
	$(RUFF) check src eval scripts tests

ingest-site:
	$(PYTHON) scripts/ingest_site.py --source local

ingest-sitemap:
	$(PYTHON) scripts/ingest_site.py --source sitemap

sync-catalog:
	$(PYTHON) scripts/sync_catalog.py

label:
	$(PYTHON) eval/label_cli.py

label-web:
	$(PYTHON) eval/label_web.py

review-web:
	$(PYTHON) eval/review_web.py

stress-test-judge:
	$(PYTHON) eval/stress_test_judge.py

eval-retrieval:
	$(PYTHON) eval/eval_retrieval.py

eval-qa:
	$(PYTHON) eval/eval_qa.py

eval: eval-retrieval eval-qa
