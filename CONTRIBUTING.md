# Contributing to soundapp

Thank you for considering contributing to soundapp!

## Development Setup

1. Fork and clone the repository:
```bash
git clone https://github.com/yourusername/soundapp.git
cd soundapp
```

2. Install dependencies (Poetry will create a virtual environment automatically):
```bash
poetry install
```

3. Install pre-commit hooks:
```bash
poetry run pre-commit install
```

## Development Workflow

### Code Style

We use the following tools to maintain code quality:

- **Black**: Code formatting
- **Ruff**: Linting
- **MyPy**: Static type checking

Run all checks before committing:

```bash
# Format code
poetry run black src tests

# Lint
poetry run ruff check src tests

# Type check
poetry run mypy src
```

### Running Tests

```bash
# Run all tests
poetry run pytest

# Run with coverage
poetry run pytest --cov=soundapp --cov-report=html

# Run specific test
poetry run pytest tests/test_soundapp.py::test_example
```

### Making Changes

1. Create a new branch:
```bash
git checkout -b feature/your-feature-name
```

2. Make your changes and write tests

3. Ensure all tests pass and code quality checks pass:
```bash
poetry run pytest
poetry run black src tests
poetry run ruff check src tests
poetry run mypy src
```

4. Commit your changes:
```bash
git add .
git commit -m "Description of changes"
```

5. Push to your fork and create a pull request

## Pull Request Guidelines

- Write clear, descriptive commit messages
- Include tests for new features
- Update documentation as needed
- Ensure all tests pass
- Follow the existing code style
- Keep pull requests focused on a single feature or fix

## Reporting Issues

When reporting issues, please include:

- Python version
- Operating system
- Steps to reproduce
- Expected behavior
- Actual behavior
- Error messages or logs

## Code of Conduct

- Be respectful and inclusive
- Welcome newcomers
- Focus on constructive feedback
- Assume good intentions

## Questions?

Feel free to open an issue for any questions about contributing.
