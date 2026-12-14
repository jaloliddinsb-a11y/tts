.PHONY: setup lint fmt typecheck test docs

setup:
	uv sync --all-packages
	uv run pre-commit install

lint:
	uv run ruff check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

typecheck:
	uv run mypy

test:
	uv run pytest --cov

docs:
	uv run mkdocs build --strict
