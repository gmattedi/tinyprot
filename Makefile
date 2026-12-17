UV ?= uv

.DEFAULT_GOAL := help

.PHONY: help sync pre-commit format lint test docs docs-serve check clean

help: ## Show available make targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-zA-Z0-9_-]+:.*## / {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## Sync all dev/eval/data/docs dependencies and install pre-commit hooks
	$(UV) sync --extra eval --extra data --extra docs && $(UV) run pre-commit install

pre-commit: ## Run all pre-commit hooks across the repository
	$(UV) run pre-commit run --all-files

format: ## Auto-fix lint issues and format code with ruff
	$(UV) run ruff check --fix . && $(UV) run ruff format .

lint: ## Run ruff lint/format checks and ty type checking
	$(UV) run ruff check . && $(UV) run ruff format --check . && $(UV) run ty check

test: ## Run the pytest test suite
	$(UV) run pytest

docs: ## Build the MkDocs site with strict validation
	$(UV) run mkdocs build --strict

docs-serve: ## Serve the MkDocs documentation locally with live reload
	$(UV) run mkdocs serve

check: pre-commit test docs ## Run pre-commit, tests, and strict docs build

clean: ## Remove build, test, lint, and Python bytecode caches
	rm -rf dist site .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -type d -name __pycache__ -prune -exec rm -rf {} +
