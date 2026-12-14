# tinyprot

`tinyprot` is a small JAX/Flax discrete diffusion model for 1D sequence generation.

This is an educational demo built to illustrate how discrete diffusion models can be used for 1D sequence generation.

## Setup

Install dependencies and set up pre-commit hooks with `uv`:

```bash
uv sync
uv run pre-commit install
```

## Development

Run linting, formatting, type checking, and tests:

```bash
uv run ruff check --fix .
uv run ruff format .
uv run ty check
uv run pytest
```
