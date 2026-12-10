"""Experiment 4: fine-tune a pretrained transformer (DeBERTa-v3) on the GPU.

Protocol, consistent with experiments 1-3:

* the train/test split is read from ``reports/results/split.json`` (identical
  essays to the scikit-learn experiments);
* a validation fold (fold ``val_fold`` of the same seeded 5-fold stratified CV)
  is carved out of the *training* set; it picks the best checkpoint and the
  blend weight. The test set is predicted once, at the end;
* hyperparameters are fixed in ``config.yaml`` (no search: one run takes about
  an hour on a laptop GPU, so a grid search is out of budget, and we say so).

The model is the transformer encoder, attention-masked mean pooling and a linear
regression head, trained with mean-squared error. Dropout is switched off,
which is common practice for transformer regression (dropout adds noise to the
output scale).

Usage::

    python -m scorepred.finetune             # full run (GPU strongly recommended)
    python -m scorepred.finetune --sample 400 --epochs 1   # smoke test
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch import nn

from scorepred.config import get_path, load_config, set_seed
from scorepred.data.load import load_essays
from scorepred.metrics import clip_scores, regression_report


# ----------------------------------------------------------------------------- model
class ScoreRegressor(nn.Module):
    """Transformer encoder + masked mean pooling + linear head -> one score."""

    def __init__(self, model_name: str, init_bias: float = 3.0, backbone=None,
                 freeze_embeddings: bool = False, gradient_checkpointing: bool = False):
        super().__init__()
        if backbone is None:
            from transformers import AutoConfig, AutoModel
            cfg = AutoConfig.from_pretrained(model_name)
            for k in ("hidden_dropout_prob", "attention_probs_dropout_prob", "pooler_dropout"):
                if hasattr(cfg, k):
                    setattr(cfg, k, 0.0)
            # Load fp32 master weights. Recent transformers releases keep the checkpoint's
            # dtype (fp16 for DeBERTa-v3), and Adam's eps=1e-8 underflows to 0 in fp16,
            # which turns the very first update into NaN. Mixed precision is applied
            # by autocast during the forward pass instead.
            backbone = AutoModel.from_pretrained(model_name, config=cfg, dtype=torch.float32)
        self.backbone = backbone.float()
        if freeze_embeddings:
            # The word-embedding table is most of DeBERTa-v3-small (128k x 768 = 98M of
            # 141M parameters). Freezing it removes its gradients and Adam state
            # (~1.2 GB), so training fits a 6 GB GPU; the encoder layers still adapt.
            self.backbone.get_input_embeddings().weight.requires_grad_(False)
        if gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()
        self.head = nn.Linear(backbone.config.hidden_size, 1)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.constant_(self.head.bias, init_bias)

    @staticmethod
    def mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * m).sum(1) / m.sum(1).clamp(min=1e-6)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(self.mean_pool(hidden, attention_mask).float()).squeeze(-1)


# ----------------------------------------------------------------------------- batching
def length_grouped_batches(lengths, batch_size: int, rng: np.random.Generator | None,
                           mega: int = 32) -> list[np.ndarray]:
    """Index batches of similar-length essays, to minimise padding.

    With ``rng`` (training): shuffle, cut into mega-batches of ``mega*batch_size``,
    sort each by length, cut into batches and shuffle the batch order.
    Without ``rng`` (inference): sort everything by length.
    """
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(-lengths, kind="stable")
        return [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    order = rng.permutation(len(lengths))
    batches = []
    for s in range(0, len(order), mega * batch_size):
        chunk = order[s:s + mega * batch_size]
        chunk = chunk[np.argsort(-lengths[chunk], kind="stable")]
        batches += [chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size)]
    return [batches[i] for i in rng.permutation(len(batches))]


def collate(encoded: list[list[int]], idx, pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    seqs = [encoded[i] for i in idx]
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s)
        mask[r, :len(s)] = 1
    return ids.to(device), mask.to(device)


@torch.no_grad()
def predict(model: nn.Module, encoded, pad_id: int, device, batch_size: int = 16,
            dtype=torch.bfloat16) -> np.ndarray:
    model.eval()
    out = np.zeros(len(encoded), dtype=np.float64)
    for idx in length_grouped_batches([len(e) for e in encoded], batch_size, None):
        ids, mask = collate(encoded, idx, pad_id, device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            out[idx] = model(ids, mask).float().cpu().numpy()
    return out


# ----------------------------------------------------------------------------- data
def load_split_frames(sample: int = 0, seed: int = 42):
    """Train/test frames with exactly the essays of ``split.json``."""
    df = load_essays().set_index("essay_id_comp", drop=False)
    split = json.load(open(get_path("results_dir") / "split.json"))
    train, test = df.loc[split["train_ids"]].reset_index(drop=True), df.loc[split["test_ids"]].reset_index(drop=True)
    if sample:
        train = train.sample(n=min(sample, len(train)), random_state=seed).reset_index(drop=True)
        test = test.sample(n=min(max(sample // 4, 20), len(test)), random_state=seed).reset_index(drop=True)
    return train, test


def validation_mask(y_train, fold: int, n_splits: int, seed: int) -> np.ndarray:
    """Boolean mask of fold ``fold`` of the project's seeded stratified K-fold CV."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, val_idx = list(cv.split(np.zeros(len(y_train)), y_train))[fold]
    mask = np.zeros(len(y_train), dtype=bool)
    mask[val_idx] = True
    return mask


def best_blend_weight(y, p_transformer, p_ridge, grid=np.linspace(0, 1, 21)) -> float:
    """Weight w of the transformer in w*p_t + (1-w)*p_r that minimises RMSE on (validation) data."""
    rmse = [np.sqrt(np.mean((clip_scores(w * p_transformer + (1 - w) * p_ridge) - y) ** 2)) for w in grid]
    return float(grid[int(np.argmin(rmse))])


# ----------------------------------------------------------------------------- training
def train_model(model, tr_enc, y_tr, va_enc, y_va, pad_id, device, fc, rng, ckpt_path=None, log=lambda *a: print(*a, flush=True)):
    head_params = list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    decay, no_decay = [], []
    for n, p in model.backbone.named_parameters():
        if p.requires_grad:
            (no_decay if p.ndim < 2 or "LayerNorm" in n or "bias" in n else decay).append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "lr": fc["lr_backbone"], "weight_decay": fc["weight_decay"]},
        {"params": no_decay, "lr": fc["lr_backbone"], "weight_decay": 0.0},
        {"params": head_params, "lr": fc["lr_head"], "weight_decay": 0.0},
    ])
    assert not any(id(p) in head_ids for p in decay + no_decay)
    steps_per_epoch = math.ceil(math.ceil(len(tr_enc) / fc["batch_size"]) / fc["grad_accum"])
    total = steps_per_epoch * fc["epochs"]
    warm = int(fc["warmup_ratio"] * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    dtype = torch.bfloat16 if fc.get("precision", "bf16") == "bf16" else torch.float16
    use_amp = device.type == "cuda"
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32)

    history, best = [], {"val_rmse": np.inf}
    step, t0 = 0, time.time()
    for epoch in range(fc["epochs"]):
        batches = length_grouped_batches([len(e) for e in tr_enc], fc["batch_size"], rng)
        eval_at = set(np.linspace(0, len(batches), fc["evals_per_epoch"] + 1, dtype=int)[1:])
        model.train()
        running = []
        for b, idx in enumerate(batches, start=1):
            ids, mask = collate(tr_enc, idx, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=use_amp):
                pred = model(ids, mask)
            loss = nn.functional.mse_loss(pred.float(), y_tr_t[idx].to(device))
            (loss / fc["grad_accum"]).backward()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}, batch {b}")
            running.append(loss.item())
            if b % fc["grad_accum"] == 0 or b == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if b in eval_at:
                p_va = predict(model, va_enc, pad_id, device, dtype=dtype)
                val_rmse = float(np.sqrt(np.mean((clip_scores(p_va) - y_va) ** 2)))
                rec = {"epoch": round(epoch + b / len(batches), 2), "step": step,
                       "train_mse": float(np.mean(running)), "val_rmse": val_rmse,
                       "minutes": round((time.time() - t0) / 60, 1)}
                history.append(rec); running = []
                log(f"[finetune] epoch {rec['epoch']:.2f} train MSE {rec['train_mse']:.4f} "
                    f"val RMSE {val_rmse:.4f} ({rec['minutes']} min)")
                if val_rmse < best["val_rmse"]:
                    best = {"val_rmse": val_rmse, "epoch": rec["epoch"], "pred_val": p_va}
                    state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
                    best["state"] = state
                    if ckpt_path is not None:
                        torch.save(state, ckpt_path)
                model.train()
    model.load_state_dict(best.pop("state"))
    return model, best, history


# ----------------------------------------------------------------------------- figure
def plot_results(summary: dict | None = None, path=None):
    """eval_09: validation learning curve + test RMSE of Ridge, transformer and blend."""
    import matplotlib.pyplot as plt
    from scorepred.plotting import BLOCK_COLORS, GRID as GRID_LINE, SERIES, TEXT_2, apply_style, save
    apply_style()
    if summary is None:
        summary = json.load(open(get_path("results_dir") / "exp4_transformer.json"))
    path = path or get_path("figures_dir") / "eval_09_transformer_finetuning.png"
    hist = pd.DataFrame(summary["history"])
    m = summary["metrics"]
    colors = {"ridge_final": BLOCK_COLORS["C"], "transformer": SERIES[3], "blend": SERIES[4]}
    labels = {"ridge_final": "Ridge C (final)", "transformer": "DeBERTa-v3-small",
              "blend": f"Blend (w={summary['blend_weight_transformer']:.2f})"}

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.4, 1]})
    a1.plot(hist["epoch"], hist["val_rmse"], marker="o", markersize=6, color=colors["transformer"],
            label="DeBERTa validation RMSE")
    a1.axhline(m["ridge_final"]["val"]["RMSE"], color=colors["ridge_final"], ls="--", lw=2,
               label="Ridge C validation RMSE")
    a1.scatter([summary["best_epoch"]], [summary["best_val_rmse"]], s=120, facecolor="none",
               edgecolor=TEXT_2, lw=1.5, zorder=5, label="selected checkpoint")
    a1.set(xlabel="epoch", ylabel="RMSE (validation fold)", title="Fine-tuning on the GPU")
    a1.legend(loc="upper right")

    names = ["ridge_final", "transformer", "blend"]
    vals = [m[n]["test"]["RMSE"] for n in names]
    ypos = np.arange(len(names))[::-1]
    # dots, not bars: the axis does not start at zero, so bar lengths would mislead
    for y, n, v in zip(ypos, names, vals):
        a2.hlines(y, min(vals) - 0.03, v, color=GRID_LINE, lw=1)
        a2.scatter([v], [y], s=90, color=colors[n], zorder=3, edgecolor="white", linewidth=2)
        a2.text(v + 0.003, y + 0.12, f"{v:.3f}", va="bottom", color=TEXT_2)
    a2.set_yticks(ypos, [labels[n] for n in names])
    a2.set(xlabel="RMSE on the test set (lower is better)", title="Held-out test set",
           xlim=(min(vals) - 0.03, max(vals) + 0.03), ylim=(-0.6, len(names) - 0.3))
    a2.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, path)
    return path


def error_by_true_score(pred_path=None) -> pd.DataFrame:
    """Mean signed error and MAE per true score for Ridge, transformer and blend (test set)."""
    results_dir = get_path("results_dir")
    df = pd.read_csv(pred_path or results_dir / "exp4_test_predictions.csv")
    rows = []
    for score, g in df.groupby("y_true"):
        row = {"true_score": int(score), "n": len(g)}
        for name in ("ridge_final", "transformer", "blend"):
            err = clip_scores(g[name].to_numpy()) - g["y_true"].to_numpy()
            row[f"{name}_mean_error"] = float(err.mean())
            row[f"{name}_MAE"] = float(np.abs(err).mean())
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(results_dir / "exp4_error_by_true_score.csv", index=False)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sample", type=int, default=0, help="subsample N training essays (smoke test)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the Hugging Face model name")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from saved results")
    args = ap.parse_args(argv)
    if args.plot_only:
        print(f"[finetune] wrote {plot_results()}")
        print(error_by_true_score().round(3).to_string(index=False))
        return None

    cfg = load_config()
    fc = dict(cfg["finetune"])
    for k, v in (("epochs", args.epochs), ("max_length", args.max_length), ("model_name", args.model)):
        if v is not None:
            fc[k] = v
    seed = set_seed()
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[finetune] WARNING: no CUDA GPU found - this will be very slow on CPU.")
    target = cfg["target"]
    results_dir = get_path("results_dir")
    ckpt_dir = get_path("cache_dir") / "transformer"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_split_frames(args.sample, seed)
    y_all = train[target].to_numpy(dtype=float)
    val = validation_mask(y_all.astype(int), fc["val_fold"], cfg["cv"]["folds"], seed)
    tr, va = train[~val].reset_index(drop=True), train[val].reset_index(drop=True)
    y_tr, y_va, y_te = (d[target].to_numpy(dtype=float) for d in (tr, va, test))
    print(f"[finetune] {fc['model_name']} on {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}); "
          f"train {len(tr)} | val {len(va)} | test {len(test)}")

    # --- Ridge reference/blend partner, computed first so problems surface before GPU training
    import joblib
    from sklearn.base import clone
    from scorepred.features import input_columns
    cols = input_columns()
    final = joblib.load(get_path("models_dir") / "final_model.joblib")
    ridge_val_fit = clone(final).fit(tr[cols], y_tr)          # same pipeline + alpha, val fold held out
    r_va = ridge_val_fit.predict(va[cols])
    r_te = final.predict(test[cols])                            # the shipped model (fit on all training data)
    print(f"[finetune] Ridge reference ready (val RMSE "
          f"{np.sqrt(np.mean((clip_scores(r_va) - y_va) ** 2)):.4f})")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(fc["model_name"])
    enc = lambda texts: tok(list(texts), truncation=True, max_length=fc["max_length"])["input_ids"]
    tr_enc, va_enc, te_enc = enc(tr["full_text"]), enc(va["full_text"]), enc(test["full_text"])
    n_trunc = sum(len(e) == fc["max_length"] for e in tr_enc + va_enc + te_enc)
    print(f"[finetune] tokenised; {n_trunc} essays truncated at {fc['max_length']} tokens")

    torch.manual_seed(seed)
    model = ScoreRegressor(fc["model_name"], init_bias=float(y_tr.mean()),
                           freeze_embeddings=fc.get("freeze_embeddings", False),
                           gradient_checkpointing=fc.get("gradient_checkpointing", False)).to(device)
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[finetune] trainable parameters: {n_train_params / 1e6:.1f}M", flush=True)
    t0 = time.time()
    model, best, history = train_model(model, tr_enc, y_tr, va_enc, y_va, tok.pad_token_id, device, fc, rng,
                                       ckpt_path=None if args.sample else ckpt_dir / "best_state.pt")
    train_minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    print(f"[finetune] trained in {train_minutes:.1f} min, peak GPU memory {peak_gb:.2f} GB", flush=True)
    p_te = predict(model, te_enc, tok.pad_token_id, device)
    p_va = best["pred_val"]

    w = best_blend_weight(y_va, p_va, r_va)
    b_te = w * p_te + (1 - w) * r_te

    rows = {
        "transformer": (p_va, p_te), "ridge_final": (r_va, r_te),
        "blend": (w * p_va + (1 - w) * r_va, b_te),
    }
    report = {}
    for name, (pv, pt) in rows.items():
        report[name] = {"val": regression_report(y_va, pv), "test": regression_report(y_te, pt)}
        print(f"[finetune] {name:<12} val RMSE {report[name]['val']['RMSE']:.4f} | "
              f"test RMSE {report[name]['test']['RMSE']:.4f} R2 {report[name]['test']['R2']:.3f} "
              f"QWK {report[name]['test']['QWK']:.3f}")

    from scorepred.evaluate import bootstrap_diff
    boot = {
        "transformer_minus_ridge": bootstrap_diff(y_te, clip_scores(p_te), clip_scores(r_te)),
        "blend_minus_ridge": bootstrap_diff(y_te, clip_scores(b_te), clip_scores(r_te)),
    }
    print(f"[finetune] bootstrap test dRMSE: {json.dumps(boot)}")

    if args.sample:
        print("[finetune] sample run: results not saved")
        return report
    summary = {
        "model_name": fc["model_name"], "hyperparameters": fc, "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__, "n_train": int(len(tr)), "n_val": int(len(va)),
        "n_test": int(len(test)), "n_truncated": int(n_trunc), "train_minutes": round(train_minutes, 1), "peak_gpu_gb": round(peak_gb, 2),
        "best_epoch": best["epoch"], "best_val_rmse": best["val_rmse"], "blend_weight_transformer": w,
        "history": history, "metrics": report, "bootstrap_test": boot,
        "note": "Hyperparameters fixed a priori; checkpoint and blend weight chosen on the validation "
                "fold only; test set predicted once.",
    }
    json.dump(summary, open(results_dir / "exp4_transformer.json", "w"), indent=2, default=float)
    pd.DataFrame({"essay_id_comp": test["essay_id_comp"], "y_true": y_te, "transformer": p_te,
                  "ridge_final": r_te, "blend": b_te}).to_csv(results_dir / "exp4_test_predictions.csv",
                                                              index=False)
    print(f"[finetune] saved {results_dir / 'exp4_transformer.json'}")
    print(f"[finetune] wrote {plot_results(summary)}")
    print(error_by_true_score().round(3).to_string(index=False))
    return report


if __name__ == "__main__":
    main()
