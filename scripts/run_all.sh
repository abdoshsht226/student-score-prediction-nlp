#!/usr/bin/env bash
# Reproduce the whole project end to end (Linux/macOS/Git Bash).
set -euo pipefail
python -m scorepred.data.acquire          # 1. download dataset + WordNet
python -m scorepred.data.load             # 2. clean -> data/processed/essays.parquet
python -m scorepred.eda                   # 3. EDA figures + summary
python scripts/precompute_embeddings.py   # 4. (optional) warm embedding cache
python -m scorepred.train                 # 5. experiments 1-3, select + save final model
python -m scorepred.evaluate              # 6. evaluation figures + result files
python scripts/build_notebooks.py         # 7. regenerate and execute notebooks
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest                                    # 8. tests
