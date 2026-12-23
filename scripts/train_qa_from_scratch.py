#!/usr/bin/env python3
"""Continue OR train my `ScratchGPT` as a Q&A / instruction model FROM SCRATCH.

No Qwen / pretrained. Optional `--checkpoint scratch_large_model_salvaged.pt`
CONTINUES an existing random-init/scratch checkpoint; it doesn't make it
pretrained. Dataset rows need `messages`, not just poems/word lists.

GPU/cloud recommended; CPU works only for smoke tests.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "src"))

import torch

from chat_masking import render_chat, validate_messages, encode_chat_assistant_only

SPECIAL = ["[PAD]", "[UNK]", "[BOS]", "[EOS]", "[CLS]", "[SEP]", "[MASK]"]


def load_tokenizer(path: Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(path))


def load_messages_jsonl(path: Path) -> list[list[dict[str, str]]]:
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip(): continue
        row = json.loads(line)
        if "messages" not in row: raise ValueError(f"{path}:{i} missing 'messages'")
        out.append(validate_messages(row["messages"], allow_last_non_assistant=True))
    return out


def rendered_and_encoded(messages, tok, max_len=None):
    return encode_chat_assistant_only(messages, tok, max_len=max_len)


def prepare_examples(rows, tok, max_len: int) -> tuple[list[dict], int, int, list]:
    good = []; skipped_short = 0; truncated = 0; samples = []
    for i, messages in enumerate(rows):
        # Require at least one assistant answer.
        if not any(m["role"] == "assistant" for m in messages): skipped_short += 1; continue
        enc_full = rendered_and_encoded(messages, tok)
        n = len(enc_full["input_ids"]); supervised_full = sum(x != -100 for x in enc_full["labels"])
        if supervised_full == 0: skipped_short += 1; continue
        if n > max_len:
            truncated += 1
            # Simple truncation can remove answer tokens. Skip overlong rows rather
            # than silently train on empty/incomplete answer; real pipeline can pack/split.
            try:
                enc = rendered_and_encoded(messages, tok, max_len=max_len)
            except ValueError:
                skipped_short += 1; continue
            if not any(x != -100 for x in enc["labels"]): skipped_short += 1; continue
        else:
            enc = enc_full
        good.append(enc)
        if len(samples) < 2:
            samples.append({"rendered": render_chat(messages), "tokens": len(enc_full["input_ids"]), "supervised": supervised_full})
    return good, skipped_short, truncated, samples


def build_model(cfg, checkpoint, device, tok, args):
    import torch.nn as nn

    class ScratchGPT(nn.Module):
        def __init__(self, vocab_size, d, layers, heads, seq):
            super().__init__(); self.seq = seq
            self.tok = nn.Embedding(vocab_size, d); self.pos = nn.Embedding(seq, d)
            self.blocks = nn.ModuleList([
                nn.TransformerEncoderLayer(d, heads, d * 4, dropout=0.0, batch_first=True,
                                           norm_first=True, activation="gelu")
                for _ in range(layers)
            ])
            self.ln = nn.LayerNorm(d); self.head = nn.Linear(d, vocab_size, bias=False)
            self.apply(self._init)

        @staticmethod
        def _init(m):
            if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)

        def forward(self, x):
            t = torch.arange(x.size(1), device=x.device); h = self.tok(x) + self.pos(t)
            mask = torch.triu(torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device), 1)
            for block in self.blocks: h = block(h, src_mask=mask, is_causal=False)
            return self.head(self.ln(h))

    if checkpoint:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        saved_cfg = ck.get("config", ck)
        mcfg = {
            "vocab_size": int(saved_cfg.get("vocab_size", tok.get_vocab_size())),
            "dim": int(saved_cfg.get("dim", saved_cfg.get("d_model", args.dim))),
            "layers": int(saved_cfg.get("layers", saved_cfg.get("n_layer", args.layers))),
            "heads": int(saved_cfg.get("heads", saved_cfg.get("n_head", args.heads))),
            "seq": int(saved_cfg.get("seq", saved_cfg.get("n_positions", args.seq))),
        }
        model = ScratchGPT(mcfg["vocab_size"], mcfg["dim"], mcfg["layers"], mcfg["heads"], mcfg["seq"])
        model_state = ck.get("model", ck.get("state_dict", ck))
        model.load_state_dict(model_state, strict=True)
        print("Continuing scratch checkpoint:", checkpoint, mcfg)
    else:
        mcfg = {"vocab_size": tok.get_vocab_size(), "dim": args.dim, "layers": args.layers,
                "heads": args.heads, "seq": args.seq}
        model = ScratchGPT(mcfg["vocab_size"], mcfg["dim"], mcfg["layers"], mcfg["heads"], mcfg["seq"]); print("Random-init scratch model:", mcfg)

    model.to(device); return model, mcfg


def collate(batch, pad_id=0, device="cpu"):
    import torch
    maxlen = max(len(x["input_ids"]) for x in batch); inputs, labels, attention = [], [], []
    for x in batch:
        ids = x["input_ids"]; lab = x["labels"]; pad = maxlen - len(ids); n = len(ids)
        inputs.append(ids + [pad_id] * pad)
        # Shift labels right by 1 for next-token prediction: logits[i] predicts token i+1
        labels.append(lab[1:] + [-100] * (pad + 1))
        attention.append([1] * n + [0] * pad)
    return {k: torch.tensor(v, dtype=torch.long, device=device) for k, v in
            [("input_ids", inputs), ("labels", labels), ("attention_mask", attention)]}


@torch.no_grad()
def evaluate(model, examples, *, batch_size, pad_id, device, vocab_size, limit=None):
    if not examples: return None
    model.eval(); total_loss = 0.0; total_batches = 0; total_supervised = 0
    examples = examples if limit is None else examples[:limit]
    for i in range(0, len(examples), batch_size):
        batch_raw = examples[i:i + batch_size]; batch = collate(batch_raw, pad_id, device)
        attn = batch.pop("attention_mask")  # causal attention still uses padded keys; labels mask pads.
        logits = model(batch["input_ids"]); logits = logits.reshape(-1, vocab_size); targets = batch["labels"].reshape(-1)
        loss = torch.nn.functional.cross_entropy(logits, targets, ignore_index=-100)
        supervised = int((targets != -100).sum().item()); total_supervised += supervised
        if supervised: total_loss += float(loss); total_batches += 1
    model.train(); return total_loss / max(total_batches, 1)


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps: return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "conversations_qa.jsonl")
    ap.add_argument("--eval-data", type=Path, default=None)
    ap.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    ap.add_argument("--checkpoint", type=Path, default=None, help="existing MY scratch checkpoint; omit for random init")
    ap.add_argument("--out", type=Path, default=ROOT / "insept_qa")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    random.seed(args.seed); torch.manual_seed(args.seed)
    tok = load_tokenizer(args.tokenizer)
    if not args.data.exists():
        raise SystemExit(f"Missing {args.data}. Provide real Q&A conversation JSONL; see examples/qa_conversations_sample.jsonl")

    raw = load_messages_jsonl(args.data); rng = random.Random(args.seed); rng.shuffle(raw)
    if args.eval_data:
        val_raw = load_messages_jsonl(args.eval_data); train_raw = raw
    else:
        n_val = max(1, int(len(raw) * args.val_fraction)) if len(raw) >= 20 else 0
        val_raw = raw[:n_val]; train_raw = raw[n_val:]

    seq = args.seq
    if args.checkpoint and args.checkpoint.exists():
        # read only config for dry-run; full loader happens in build_model
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True); saved_cfg = ck.get("config", {})
        seq = int(saved_cfg.get("seq", args.seq))

    train, skipped_train, trunc_train, samples = prepare_examples(train_raw, tok, seq)
    val, skipped_val, trunc_val, _ = prepare_examples(val_raw, tok, seq)
    print(f"raw train={len(train_raw)} val={len(val_raw)}")
    print(f"usable train={len(train)} skipped={skipped_train} overlong={trunc_train}")
    print(f"usable val={len(val)} skipped={skipped_val} overlong={trunc_val}")
    print("sample rendered + masked stats:", json.dumps(samples[:1], ensure_ascii=False, indent=2)[:1200])

    if args.dry_run:
        print("dry-run only. Real Q&A model needs real data + GPU + eval + safety."); return
    if not train: raise SystemExit("No usable short assistant Q&A examples. Increase seq or provide shorter real Q&A.")

    device = "cuda" if torch.cuda.is_available() else "cpu"; print("device", device)
    checkpoint_path = args.checkpoint if args.checkpoint and args.checkpoint.exists() else None
    model, mcfg = build_model(None, checkpoint_path, device, tok, args)
    vocab_size = model.tok.weight.size(0); pad_id = tok.token_to_id("[PAD]") or 0
    n_params = sum(p.numel() for p in model.parameters()); print(f"params={n_params:,}")
    print("NOTE: output quality depends on real instruction data + eval + safety; not inherently Q&A.")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train) + args.batch_size - 1) // args.batch_size); total_steps = max(1, steps_per_epoch * args.epochs); global_step = 0
    use_amp = device == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp); history = []; best_val = float("inf"); best_path = args.out / "best.pt"; last_path = args.out / "last.pt"
    args.out.mkdir(parents=True, exist_ok=True); t0 = time.time(); model.train()

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train); epoch_loss = 0.0; seen_batches = 0
        for i in range(0, len(train), args.batch_size):
            raw_batch = train[i:i + args.batch_size]; batch = collate(raw_batch, pad_id, device); batch.pop("attention_mask")
            targets = batch["labels"].reshape(-1); inp = batch["input_ids"]
            current_lr = lr_at(global_step, total_steps, args.warmup_steps, args.lr)
            for g in opt.param_groups: g["lr"] = current_lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(inp); loss = torch.nn.functional.cross_entropy(logits.reshape(-1, vocab_size), targets, ignore_index=-100)
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip); scaler.step(opt); scaler.update(); global_step += 1
            epoch_loss += float(loss); seen_batches += 1
            if global_step % 50 == 0: print(f"epoch {epoch} step {global_step}/{total_steps} loss {float(loss):.4f} lr {current_lr:.3e}")

        val_loss = evaluate(model, val, batch_size=args.batch_size, pad_id=pad_id, device=device, vocab_size=vocab_size, limit=200)
        train_loss = epoch_loss / max(seen_batches, 1); record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "time": time.time() - t0}; history.append(record); print("EPOCH", json.dumps(record))
        payload = {"model": model.state_dict(), "config": mcfg, "epoch": epoch, "step": global_step, "val_loss": val_loss, "history": history, "note": "MY scratch Q&A checkpoint; evaluate generated QA + safety + grounding separately."}
        torch.save(payload, last_path)
        if val_loss is None or val_loss < best_val:
            best_val = val_loss if val_loss is not None else best_val; torch.save(payload, best_path); print("saved best", best_path)

    print("saved last", last_path, "best", best_path); print("Run scripts/evaluate_qa.py on held-out generated answers; LM val loss alone is insufficient.")


if __name__ == "__main__":
    main()
