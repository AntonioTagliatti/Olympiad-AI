.PHONY: install test smoke lint format figures paper clean

install:            ## editable install with dev tools
	pip install -e ".[dev,plots]"

test:               ## unit tests (CPU, seconds)
	pytest

smoke:              ## full pipeline on a tiny random model (CPU, ~1 min; needs .[train])
	OLYMPIAD_SMOKE=1 pytest tests/test_smoke_pipeline.py

lint:
	ruff check src tests scripts
	ruff format --check src tests scripts

format:
	ruff check --fix src tests scripts
	ruff format src tests scripts

figures:            ## results table + docs/figures/results.{png,svg}
	python scripts/plot_results.py

paper:              ## build paper/main.pdf (needs a TeX distribution with latexmk)
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex && latexmk -c

clean:
	rm -rf .pytest_cache .ruff_cache build dist src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
