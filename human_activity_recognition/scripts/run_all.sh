#!/bin/sh
# Full reproduction, from download to documents. Finished training runs are skipped on a re-run.
set -e
cd "$(dirname "$0")/.."
python -m src.data.download
python -m src.data.preprocessing
python -m src.features.feature_extraction
python -m src.training.train_ml
python -m src.training.train_dl
python -m src.training.evaluate
python scripts/build_notebooks.py
python scripts/build_proposal.py
python scripts/build_report.py
python scripts/build_presentation.py
python -m pytest -q
