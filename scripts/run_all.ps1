# Reproduce the whole project end to end (Windows PowerShell).
$ErrorActionPreference = "Stop"
python -m scorepred.data.acquire;        if (-not $?) { exit 1 }
python -m scorepred.data.load;           if (-not $?) { exit 1 }
python -m scorepred.eda;                 if (-not $?) { exit 1 }
python scripts/precompute_embeddings.py; if (-not $?) { exit 1 }
python -m scorepred.train;               if (-not $?) { exit 1 }
python -m scorepred.evaluate;            if (-not $?) { exit 1 }
python scripts/build_notebooks.py;       if (-not $?) { exit 1 }
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb notebooks/02_experiments_and_results.ipynb
pytest
