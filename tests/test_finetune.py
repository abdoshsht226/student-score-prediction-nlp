"""Tests for the transformer fine-tuning utilities (Experiment 4).

They use a tiny randomly initialised BERT (no download, CPU only), so they test
the mechanics (batching, pooling, training step, validation fold, blending),
not the model quality.
"""
import numpy as np
import pytest
import torch
from sklearn.model_selection import StratifiedKFold

from scorepred.finetune import (ScoreRegressor, best_blend_weight, collate, length_grouped_batches, predict,
                                train_model, validation_mask)


@pytest.fixture
def tiny_model():
    from transformers import BertConfig, BertModel
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    return ScoreRegressor("tiny", init_bias=3.0, backbone=BertModel(cfg))


def test_length_grouped_batches_cover_every_index_once():
    lengths = np.random.default_rng(0).integers(5, 500, size=103)
    for rng in (np.random.default_rng(1), None):
        batches = length_grouped_batches(lengths, 4, rng, mega=3)
        flat = np.concatenate(batches)
        assert sorted(flat.tolist()) == list(range(103))
        assert all(len(b) <= 4 for b in batches)


def test_length_grouping_reduces_padding():
    lengths = np.random.default_rng(0).integers(5, 1000, size=400)
    grouped = length_grouped_batches(lengths, 8, np.random.default_rng(0))
    random_batches = np.array_split(np.random.default_rng(0).permutation(400), 50)
    pad = lambda bs: sum(len(b) * lengths[b].max() - lengths[b].sum() for b in bs)
    assert pad(grouped) < 0.5 * pad(random_batches)


def test_collate_pads_and_masks():
    ids, mask = collate([[5, 6, 7], [8]], [0, 1], pad_id=0, device=torch.device("cpu"))
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]


def test_mean_pool_ignores_padding():
    hidden = torch.tensor([[[1.0], [3.0], [100.0]]])
    mask = torch.tensor([[1, 1, 0]])
    assert ScoreRegressor.mean_pool(hidden, mask).item() == pytest.approx(2.0)


def test_padding_does_not_change_prediction(tiny_model):
    tiny_model.eval()
    dev = torch.device("cpu")
    a = predict(tiny_model, [[1, 2, 3]], 0, dev)
    b = predict(tiny_model, [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10]], 0, dev)[:1]
    assert a[0] == pytest.approx(b[0], abs=1e-4)


def test_head_bias_starts_at_mean(tiny_model):
    assert tiny_model.head.bias.item() == pytest.approx(3.0)


def test_training_reduces_validation_error(tiny_model):
    rng = np.random.default_rng(0)
    # learnable synthetic task: score = 1 + number of token-7s (capped at 5)
    enc = [[int(t) for t in rng.choice([7, 8, 9], size=rng.integers(4, 12))] for _ in range(120)]
    y = np.array([min(1 + e.count(7), 6) for e in enc], dtype=float)
    fc = {"batch_size": 8, "grad_accum": 1, "epochs": 6, "lr_backbone": 3e-3, "lr_head": 1e-2,
          "weight_decay": 0.0, "warmup_ratio": 0.1, "evals_per_epoch": 1, "precision": "bf16"}
    dev = torch.device("cpu")
    before = np.sqrt(np.mean((predict(tiny_model, enc[100:], 0, dev) - y[100:]) ** 2))
    model, best, history = train_model(tiny_model, enc[:100], y[:100], enc[100:], y[100:], 0, dev, fc,
                                       np.random.default_rng(0))
    assert len(history) == 6
    assert best["val_rmse"] == min(h["val_rmse"] for h in history)
    assert best["val_rmse"] < before
    # the restored weights are those of the best checkpoint
    after = np.sqrt(np.mean((np.clip(predict(model, enc[100:], 0, dev), 1, 6) - y[100:]) ** 2))
    assert after == pytest.approx(best["val_rmse"], abs=1e-4)


def test_validation_fold_matches_project_cv():
    y = np.repeat([1, 2, 3, 4, 5, 6], 20)
    mask = validation_mask(y, fold=0, n_splits=5, seed=42)
    _, idx = next(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    assert np.flatnonzero(mask).tolist() == sorted(idx.tolist())
    assert mask.sum() == 24


def test_best_blend_weight():
    y = np.array([1.0, 2, 3, 4, 5, 6])
    assert best_blend_weight(y, y, y + 1) == 1.0
    assert best_blend_weight(y, y - 1.5, y) == 0.0
    assert 0.3 < best_blend_weight(y, y + 0.5, y - 0.5) < 0.7


def test_backbone_parameters_are_float32():
    """Adam on fp16 master weights produces NaN (eps underflows); weights must be fp32."""
    from transformers import BertConfig, BertModel
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    model = ScoreRegressor("tiny", backbone=BertModel(cfg).half())
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_freeze_embeddings_excludes_table_from_training(tiny_model):
    from transformers import BertConfig, BertModel
    cfg = BertConfig(vocab_size=50, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                     intermediate_size=32, max_position_embeddings=64)
    m = ScoreRegressor("tiny", backbone=BertModel(cfg), freeze_embeddings=True)
    assert not m.backbone.get_input_embeddings().weight.requires_grad
    assert m.head.weight.requires_grad
