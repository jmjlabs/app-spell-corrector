.PHONY: install build test lint clean

install:
	uv sync

build:
	uv build || python3 -m compileall src tests

test:
	uv run pytest -q || pytest -q

lint:
	uvx ruff check . && uvx ruff format --check .

clean:
	rm -rf dist build .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +
