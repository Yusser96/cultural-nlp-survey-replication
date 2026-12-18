#!/usr/bin/env bash
# Regenerate every data figure and re-check every reported number. Run from the repository root.
set -euo pipefail
cd "$(dirname "$0")"
python src/make_corpus_figures.py
python src/make_agreement_figures.py
python src/paper_numbers.py
