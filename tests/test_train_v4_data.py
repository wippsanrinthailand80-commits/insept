import json
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

sys_path_setup = __import__("sys").path.insert(0, "scripts")  # noqa: F841

from train_v4 import bucket_batches, collate, lr_at  # noqa: E402


def test_lr_schedule_warmup_and_decay():
    assert lr_at(0, 100, 10, 3e-4) < 3e-4
    assert lr_at(10, 100, 10, 3e-4) == pytest.approx(3e-4)
    assert lr_at(99, 100, 10, 3e-4) < 3e-4
    assert lr_at(100, 100, 10, 3e-4) < 1e-6


def test_bucket_batches_covers_all_examples():
    rng = random.Random(0)
    examples = [{"input_ids": list(range(i + 1)), "labels": [1] * (i + 1)} for i in range(10)]
    batches = bucket_batches(examples, 3, 16, rng)
    flat = [id(x) for b in batches for x in b]
    assert len(flat) == 10
    assert len(set(flat)) == 10


def test_collate_pads_labels_with_ignore_index():
    batch = [
        {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
        {"input_ids": [4], "labels": [4]},
    ]
    out = collate(batch, pad_id=0, device="cpu")
    assert out["input_ids"].shape == (2, 3)
    # Labels are shifted right by 1 for next-token prediction (logits[i] -> token i+1),
    # then padded with -100: [2,3,-100] and [-100,-100,-100].
    assert out["labels"].tolist() == [[2, 3, -100], [-100, -100, -100]]
    assert out["input_ids"].tolist() == [[1, 2, 3], [4, 0, 0]]


def test_v4_config_has_qramola_and_context():
    cfg = json.loads(Path("configs/insept_v4.json").read_text(encoding="utf-8"))
    assert cfg["seq"] == 2048
    assert cfg["dim"] == 768 and cfg["layers"] == 12 and cfg["heads"] == 12
    assert cfg["vocab_size"] == 65636


def test_qramola_corpus_is_parseable():
    from src.qramola_kv import parse_qramola_line

    lines = [l for l in Path("data/qramola_corpus.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 1000
    for line in lines[:200]:
        pairs = parse_qramola_line(line.split(" ")[0], tone_max=26)
        assert pairs
