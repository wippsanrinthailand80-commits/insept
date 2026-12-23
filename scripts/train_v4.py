#!/usr/bin/env python3
"""insept V4 trainer — from-scratch ScratchGPT on T4/Colab.

V4 = V3 recipe with 2048 context, the combined QA+roleplay chat set
(`data/train_full.jsonl`, assistant-only loss) plus the QRaMola corpus mixed
into plain LM batches (same as V3).

Differences from `scripts/train_qa_from_scratch.py`:
  * gradient checkpointing + length-bucketed batches (fits T4 at seq=2048)
  * plain-LM batch mixing (`--lm-corpus`, e.g. data/qramola_corpus.txt)
  * periodic checkpointing + resume (Colab disconnects)
  * `--max-steps` session budget, cosine schedule recomputed from it

Checkpoint format matches the open format in OPEN_TRAINING.md and loads with
`src/scratch_kv_cache.load_kv_model` / `src/insept_chat.InseptChat`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn as nn
import torch.nn.functional as F

from chat_masking import encode_chat_assistant_only, render_chat, validate_messages

DEFAULT_CONFIG = ROOT / "configs" / "insept_v4.json"


# ---------------------------------------------------------------------------
# Model (state-dict compatible with src/scratch_kv_cache.ScratchGPTKV)
# ---------------------------------------------------------------------------
class ScratchGPT(nn.Module):
    def __init__(self, vocab_size: int, d: int, layers: int, heads: int, seq: int, *, grad_checkpointing: bool = False):
        super().__init__()
        self.seq = seq
        self.grad_checkpointing = grad_checkpointing
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d, heads, d * 4, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"
                )
                for _ in range(layers)
            ]
        )
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, x):
        t = torch.arange(x.size(1), device=x.device)
        h = self.tok(x) + self.pos(t)
        mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), 1)
        for block in self.blocks:
            if self.grad_checkpointing and self.training:
                h = torch.utils.checkpoint.checkpoint(block, h, src_mask=mask, is_causal=False, use_reentrant=False)
            else:
                h = block(h, src_mask=mask, is_causal=False)
        return self.head(self.ln(h))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_chat_rows(path: Path) -> list[list[dict[str, str]]]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "messages" not in row:
            raise ValueError(f"{path}:{i} missing 'messages'")
        rows.append(validate_messages(row["messages"], allow_last_non_assistant=True))
    return rows


def encode_chat_rows(rows, tok, seq: int, *, seed: int = 42) -> tuple[list[dict], int]:
    rng = random.Random(seed)
    out, skipped = [], 0
    for messages in rows:
        if not any(m["role"] == "assistant" for m in messages):
            skipped += 1
            continue
        try:
            enc = encode_chat_assistant_only(messages, tok)
        except ValueError:
            skipped += 1
            continue
        ids, labels = enc["input_ids"], enc["labels"]
        if len(ids) > seq:  # keep the tail; answer tends to be at the end
            cut = len(ids) - seq
            ids, labels = ids[cut:], labels[cut:]
            # drop unmasked prefix tokens so positions stay aligned
            while labels and labels[0] == -100 and len(labels) > 1:
                labels = labels[1:]
                ids = ids[1:]
        if not any(x != -100 for x in labels):
            skipped += 1
            continue
        out.append({"input_ids": ids, "labels": labels})
    rng.shuffle(out)
    return out, skipped


def load_lm_stream(paths: list[Path], tok, *, max_tokens: int = 2_000_000) -> torch.Tensor:
    ids: list[int] = []
    for path in paths:
        if not path.exists():
            print(f"[warn] lm corpus missing: {path}")
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                ids.extend(tok.encode(line.rstrip("\n"), add_special_tokens=False).ids)
                ids.append(tok.token_to_id("[EOS]") or 0)
                if len(ids) >= max_tokens:
                    break
        if len(ids) >= max_tokens:
            break
    return torch.tensor(ids[:max_tokens], dtype=torch.long)


def bucket_batches(examples: list[dict], batch_size: int, seq: int, rng: random.Random) -> list[list[dict]]:
    """Length-bucketed batches: shuffle, sort by length, chunk, shuffle order."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    order.sort(key=lambda i: len(examples[i]["input_ids"]))
    batches = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    rng.shuffle(batches)
    return [[examples[i] for i in batch] for batch in batches]


def collate(batch: list[dict], pad_id: int, device: str) -> dict[str, torch.Tensor]:
    maxlen = max(len(x["input_ids"]) for x in batch)
    inputs, labels = [], []
    for x in batch:
        ids, lab = x["input_ids"], x["labels"]
        pad = maxlen - len(ids)
        inputs.append(ids + [pad_id] * pad)
        # Shift labels right by 1 for next-token prediction: logits[i] predicts token i+1
        # lab contains assistant-only labels; shift ensures labels[i] = next_token_after_ids[i]
        labels.append(lab[1:] + [-100] * (pad + 1))
    return {
        "input_ids": torch.tensor(inputs, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }


# ---------------------------------------------------------------------------
# Eval + schedule
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, examples, *, batch_size, pad_id, device, vocab_size, limit=200) -> float | None:
    if not examples:
        return None
    model.eval()
    total, batches = 0.0, 0
    for i in range(0, min(len(examples), limit), batch_size):
        batch = collate(examples[i : i + batch_size], pad_id, device)
        logits = model(batch["input_ids"]).reshape(-1, vocab_size)
        loss = F.cross_entropy(logits, batch["labels"].reshape(-1), ignore_index=-100)
        if torch.isfinite(loss):
            total += float(loss)
            batches += 1
    model.train()
    return total / batches if batches else None


def lr_at(step: int, total: int, warmup: int, base_lr: float) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def checkpoint_payload(model, mcfg, *, epoch, step, val_loss, history, n_params, extra=None) -> dict:
    payload = {
        "model": model.state_dict(),
        "config": mcfg,
        "epoch": epoch,
        "step": step,
        "val_loss": val_loss,
        "history": history,
        "params": n_params,
        "note": "insept V4 from-scratch checkpoint; LM val loss is not Q&A correctness. Evaluate generated QA + safety.",
    }
    if extra:
        payload.update(extra)
    return payload


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "train_full.jsonl")
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--lm-corpus", type=Path, nargs="*", default=[ROOT / "data" / "qramola_corpus.txt", ROOT / "data" / "seed_corpus.txt"])
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "insept_v4")
    ap.add_argument("--seq", type=int, default=None)
    ap.add_argument("--dim", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = epochs * steps_per_epoch")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.03)
    ap.add_argument("--lm-prob", type=float, default=0.15, help="fraction of steps that are plain-LM (QRaMola/corpus) batches")
    ap.add_argument("--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--save-every", type=int, default=250, help="save step checkpoints every N optimizer steps")
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg_raw = json.loads(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    seq = args.seq or int(cfg_raw.get("seq", 2048))
    dim = args.dim or int(cfg_raw.get("dim", 768))
    layers = args.layers or int(cfg_raw.get("layers", 12))
    heads = args.heads or int(cfg_raw.get("heads", 12))
    mcfg = {"vocab_size": None, "dim": dim, "layers": layers, "heads": heads, "seq": seq}

    random.seed(args.seed); torch.manual_seed(args.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[v4] device={device} seq={seq} dim={dim} layers={layers} heads={heads}")
    if device == "cuda":
        print(f"[v4] gpu={torch.cuda.get_device_name(0)} vram={torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.tokenizer))
    mcfg["vocab_size"] = tok.get_vocab_size()
    print(f"[v4] tokenizer vocab={mcfg['vocab_size']}")

    if not args.data.exists():
        raise SystemExit(f"missing chat data: {args.data}")
    rows = load_chat_rows(args.data)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if args.eval_data and args.eval_data.exists():
        val_rows = load_chat_rows(args.eval_data)
    else:
        n_val = max(1, int(len(rows) * args.val_fraction))
        val_rows, rows = rows[:n_val], rows[n_val:]

    train, skipped = encode_chat_rows(rows, tok, seq, seed=args.seed)
    val, _ = encode_chat_rows(val_rows, tok, seq, seed=args.seed + 1)
    print(f"[v4] chat train usable={len(train)} skipped={skipped} val={len(val)}")

    lm_stream = load_lm_stream(args.lm_corpus, tok) if args.lm_prob > 0 else torch.empty(0, dtype=torch.long)
    if 0 < len(lm_stream) <= seq + 2:
        print(f"[v4] plain-LM stream too short ({len(lm_stream)} tokens); disabling LM batches")
        lm_stream = torch.empty(0, dtype=torch.long)
    if len(lm_stream):
        print(f"[v4] plain-LM stream tokens={len(lm_stream):,} from {[p.name for p in args.lm_corpus if p.exists()]}")
    if not train and not len(lm_stream):
        raise SystemExit("no training data")

    if args.dry_run:
        sample = train[0] if train else None
        print(json.dumps({
            "seq": seq,
            "train_examples": len(train),
            "val_examples": len(val),
            "lm_tokens": int(len(lm_stream)),
            "sample_tokens": len(sample["input_ids"]) if sample else 0,
            "sample_supervised": sum(x != -100 for x in sample["labels"]) if sample else 0,
            "steps_per_epoch": math.ceil(len(train) / args.batch_size) if train else 0,
        }, indent=2))
        print("[v4] dry-run ok; no training performed")
        return

    model = ScratchGPT(mcfg["vocab_size"], dim, layers, heads, seq, grad_checkpointing=args.grad_checkpointing).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[v4] params={n_params:,} ({n_params/1e6:.1f}M) FROM SCRATCH: random init (std=0.02), "
          f"no pretrained weights, no LoRA/adapters, grad_checkpointing={args.grad_checkpointing}")
    print(f"[v4] expected first-step loss ~= ln(vocab) = {math.log(mcfg['vocab_size']):.3f} (random-init signature)")

    if args.resume and Path(args.resume).exists():
        ck = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(ck["model"], strict=True)
        print(f"[v4] resumed OUR scratch weights from {args.resume} (step={ck.get('step')}); still from-scratch training, not fine-tuning")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad_id = tok.token_to_id("[PAD]") or 0
    vocab_size = mcfg["vocab_size"]

    batches_per_epoch = max(1, math.ceil(len(train) / args.batch_size)) if train else 0
    total_steps = args.max_steps or max(1, batches_per_epoch * args.epochs)
    print(f"[v4] steps/epoch={batches_per_epoch} total_steps={total_steps} grad_accum={args.grad_accum} "
          f"effective_batch={args.batch_size * args.grad_accum}")

    args.out.mkdir(parents=True, exist_ok=True)
    history: list[dict] = []
    best_val = float("inf")
    global_step = 0
    micro = 0
    first_loss_logged = False
    t0 = time.time()
    model.train()
    opt.zero_grad(set_to_none=True)

    def lm_batch() -> dict[str, torch.Tensor]:
        starts = torch.randint(0, max(1, len(lm_stream) - seq - 1), (args.batch_size,))
        xs = torch.stack([lm_stream[i : i + seq] for i in starts]).to(device)
        ys = torch.stack([lm_stream[i + 1 : i + 1 + seq] for i in starts]).to(device)
        return {"input_ids": xs, "labels": ys}

    def save(tag: str, val_loss) -> None:
        payload = checkpoint_payload(
            model, mcfg, epoch=epoch_no, step=global_step, val_loss=val_loss, history=history,
            n_params=n_params, extra={"qramola": bool(len(lm_stream)), "lm_corpus": [p.name for p in args.lm_corpus]},
        )
        torch.save(payload, args.out / f"{tag}.pt")
        print(f"[v4] saved {args.out / f'{tag}.pt'}")

    epoch_no = 0
    for epoch_no in range(1, args.epochs + 1):
        if global_step >= total_steps:
            break
        rng_b = random.Random(args.seed + epoch_no)
        batches = bucket_batches(train, args.batch_size, seq, rng_b) if train else []
        epoch_loss, seen = 0.0, 0
        for batch_examples in batches:
            if global_step >= total_steps:
                break
            micro += 1
            if lm_stream.numel() and random.random() < args.lm_prob:
                batch = lm_batch()
            else:
                batch = collate(batch_examples, pad_id, device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(batch["input_ids"])
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), batch["labels"].reshape(-1), ignore_index=-100) / args.grad_accum
            scaler.scale(loss).backward()
            epoch_loss += float(loss) * args.grad_accum
            seen += 1
            if not first_loss_logged:
                first_loss = float(loss) * args.grad_accum
                expected = math.log(vocab_size)
                print(f"[v4] first loss={first_loss:.3f} (random-init expectation ~{expected:.2f}); "
                      f"from-scratch check {'OK' if first_loss >= expected - 2.0 or args.resume else 'SUSPICIOUS'}")
                if first_loss < expected - 2.0 and not args.resume:
                    print("[v4][WARN] loss is far below random-init expectation — verify no pretrained weights are being loaded")
                first_loss_logged = True

            if micro % args.grad_accum == 0:
                current_lr = lr_at(global_step, total_steps, args.warmup_steps, args.lr)
                for g in opt.param_groups:
                    g["lr"] = current_lr
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % 25 == 0:
                    print(f"[v4] epoch {epoch_no} step {global_step}/{total_steps} loss={float(loss)*args.grad_accum:.4f} "
                          f"lr={current_lr:.2e} elapsed={(time.time()-t0)/60:.1f}m")
                if args.save_every and global_step % args.save_every == 0:
                    save(f"step-{global_step}", None)

        if seen:
            val_loss = evaluate(model, val, batch_size=args.batch_size, pad_id=pad_id, device=device, vocab_size=vocab_size)
            record = {"epoch": epoch_no, "step": global_step, "train_loss": epoch_loss / seen, "val_loss": val_loss, "minutes": round((time.time()-t0)/60, 1)}
            history.append(record)
            print("[v4] EPOCH", json.dumps(record))
            save("last", val_loss)
            if val_loss is not None and val_loss < best_val:
                best_val = val_loss
                save("best", val_loss)

    save("last", history[-1]["val_loss"] if history else None)
    print(f"[v4] done in {(time.time()-t0)/60:.1f}m. Evaluate with scripts/evaluate_qa.py; LM loss is not correctness.")


if __name__ == "__main__":
    main()
