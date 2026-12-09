# data/

This folder is intentionally empty in the repository. Run

```bash
python -m scorepred.data.acquire   # downloads data/raw/persuade_corpus_2.0_train.csv (~617 MB)
python -m scorepred.data.load      # writes data/processed/essays.parquet
```

`data/cache/` holds the sentence-embedding cache and joblib pipeline cache created during
training. All three sub-folders are git-ignored. See [DATASET.md](../DATASET.md).
