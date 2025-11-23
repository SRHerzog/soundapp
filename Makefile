.PHONY: help install install-dev test coverage lint format type-check clean build docs train train-dual notebook

help:
	@echo "Available commands:"
	@echo "  make install        Install package"
	@echo "  make install-dev    Install package with development dependencies"
	@echo "  make test           Run tests"
	@echo "  make coverage       Run tests with coverage report"
	@echo "  make lint           Run linting checks"
	@echo "  make format         Format code with black"
	@echo "  make type-check     Run type checking with mypy"
	@echo "  make clean          Clean build artifacts"
	@echo "  make build          Build distribution packages"
	@echo "  make docs           Build documentation"
	@echo "  make train          Train model on data directory"
	@echo "  make train-dual     Train trumpet and saxophone binary classifiers"
	@echo "  make notebook       Launch Jupyter notebook"

install:
	poetry install --only main

install-dev:
	poetry install
	poetry run pre-commit install

test:
	poetry run pytest

coverage:
	poetry run pytest --cov=soundapp --cov-report=term-missing --cov-report=html

lint:
	poetry run ruff check src tests

format:
	poetry run black src tests
	poetry run ruff check --fix src tests

type-check:
	poetry run mypy src

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

build: clean
	poetry build

docs:
	cd docs && poetry run make html

train:
	poetry run python train_model.py

train-dual:
	poetry run python train_dual_models.py

notebook:
	poetry run jupyter notebook notebooks/demo.ipynb
