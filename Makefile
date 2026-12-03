LIB = src/tsod

.PHONY: check build lint format typecheck test coverage docs convert-notebooks clean

check: lint typecheck test

build: test
	uv build

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run ty check src tests

test:
	uv run pytest

coverage:
	uv run pytest --cov-report html --cov=$(LIB) tests/

convert-notebooks:
	uv run python scripts/convert_docs_notebooks.py

docs: convert-notebooks
	cd docs && uv run quartodoc build
	uv run quarto render docs

clean:
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .coverage
	rm -rf dist
	rm -rf docs/_build
