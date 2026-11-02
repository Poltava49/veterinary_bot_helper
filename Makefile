.DEFAULT_GOAL := help
UV := uv
RUN := $(UV) run --locked --no-default-groups --group dev --extra bot --extra ocr

.PHONY: help setup lint format format-check types test test-cov security check
help:
	@echo "make setup | lint | format | format-check | types | test-cov | security | check"
setup:
	$(UV) sync --locked --no-default-groups --group dev --extra bot --extra ocr
lint:
	$(RUN) ruff check src tests scripts notebooks
	$(RUN) dotenv-linter .env.example
format:
	$(RUN) ruff format src tests scripts notebooks
format-check:
	$(RUN) ruff format --check src tests scripts notebooks
types:
	$(RUN) mypy
test:
	$(RUN) pytest
test-cov:
	$(RUN) pytest --cov=veterinary_helper --cov-branch --cov-report=term-missing --cov-report=json --cov-report=xml
	$(RUN) python scripts/check_coverage.py coverage.json
security:
	$(RUN) bandit -r src scripts
	$(UV) export --locked --no-default-groups --group dev --extra bot --extra ocr --no-emit-project --output-file /tmp/vet-audit.txt > /dev/null
	$(RUN) pip-audit --strict --disable-pip --require-hashes -r /tmp/vet-audit.txt
check: lint format-check types test-cov security
