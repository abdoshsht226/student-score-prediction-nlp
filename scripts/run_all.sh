#!/usr/bin/env bash
# Reproduce the whole project end to end (Linux/macOS/Git Bash).
# Experiment 4 (transformer fine-tuning, ~2.5 h) runs only when a CUDA GPU is
# available; set SKIP_FINETUNE=1 to skip it anyway.
set -euo pipefail
python -m scorepred.data.acquire          # 1. download dataset + WordNet
python -m scorepred.data.load             # 2. clean -> data/processed/essays.parquet
python -m scorepred.eda                   # 3. EDA figures + summary
python scripts/precompute_embeddings.py   # 4. (optional) warm embedding cache
python -m scorepred.train                 # 5. experiments 1-3, select + save final model
python -m scorepred.evaluate              # 6. evaluation figures + result files
# 7. experiment 4: fine-tune DeBERTa-v3-small (needs a CUDA GPU)
if [ "${SKIP_FINETUNE:-0}" = "1" ]; then
    echo "[run_all] SKIP_FINETUNE=1 - skipping experiment 4"
elif python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "[run_all] CUDA GPU found - running experiment 4 (about 2.5 h on an RTX 3050)"
    python -m scorepred.finetune
else
    echo "[run_all] no CUDA GPU - skipping experiment 4 (saved results in reports/results/exp4_* are kept)"
fi
python scripts/build_notebooks.py         # 8. regenerate and execute notebooks
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
pytest                                    # 9. tests
