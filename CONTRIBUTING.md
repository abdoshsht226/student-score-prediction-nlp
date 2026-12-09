# Contributing

Thanks for your interest! This is a university course project, but issues and pull
requests are welcome.

## Setup

```bash
git clone https://github.com/abdoshsht226/student-score-prediction-nlp.git
cd student-score-prediction-nlp
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Workflow

1. Create a branch: `git checkout -b feature/short-description`.
2. Keep code inside `src/scorepred/` modular (one responsibility per module).
3. Every preprocessing step that learns from data **must** live inside the scikit-learn
   pipeline (`scorepred/features.py`) so it is fitted on training folds only.
4. Never use the test split for tuning or model selection.
5. Add or update tests in `tests/` and run them:
   ```bash
   pytest -m "not slow"   # fast unit tests, no dataset needed
   pytest                 # everything (needs dataset + trained model)
   ```
6. If results change, re-run `python -m scorepred.train` and `python -m scorepred.evaluate`
   and update the numbers in the documentation. **Never edit result files by hand.**
7. Open a pull request describing what changed and why.

## Style

* Python ≥ 3.10, PEP 8, type hints where helpful, docstrings explaining *why*.
* No hard-coded absolute paths: use `scorepred.config.get_path`.
* Do not commit data, caches, credentials or large binaries (see `.gitignore`).

## Data ethics

Do not add protected attributes (gender, race/ethnicity, disability) as model inputs.
They are used only to audit model errors.
