# Reproduce the whole project end to end (Windows PowerShell).
# Experiment 4 (transformer fine-tuning, ~2.5 h) runs only when a CUDA GPU is
# available; set $env:SKIP_FINETUNE = "1" to skip it anyway.
$ErrorActionPreference = "Stop"
python -m scorepred.data.acquire;        if (-not $?) { exit 1 }
python -m scorepred.data.load;           if (-not $?) { exit 1 }
python -m scorepred.eda;                 if (-not $?) { exit 1 }
python scripts/precompute_embeddings.py; if (-not $?) { exit 1 }
python -m scorepred.train;               if (-not $?) { exit 1 }
python -m scorepred.evaluate;            if (-not $?) { exit 1 }
# Experiment 4: fine-tune DeBERTa-v3-small (needs a CUDA GPU)
if ($env:SKIP_FINETUNE -eq "1") {
    Write-Host "[run_all] SKIP_FINETUNE=1 - skipping experiment 4"
} else {
    # prints 1/0 and always exits 0, so no PowerShell version treats "no GPU" as an error
    $hasGpu = python -c "import torch; print(int(torch.cuda.is_available()))"
    if ("$hasGpu".Trim() -eq "1") {
        Write-Host "[run_all] CUDA GPU found - running experiment 4 (about 2.5 h on an RTX 3050)"
        python -m scorepred.finetune;    if (-not $?) { exit 1 }
    } else {
        Write-Host "[run_all] no CUDA GPU - skipping experiment 4 (saved results in reports/results/exp4_* are kept)"
    }
}
python scripts/build_notebooks.py;       if (-not $?) { exit 1 }
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb notebooks/02_experiments_and_results.ipynb
pytest
