#!/usr/bin/env python3
"""Real LoRA / QLoRA fine-tuning for pretrained instruction models (GPU).

Correct tokenizer rule:
  Simple LoRA/QLoRA uses the BASE MODEL'S tokenizer.
  Do NOT resize Qwen embeddings to my separate tokenizer and leave only
  adapters trained; pretrained token IDs would stop matching.

Dataset JSONL:
  {"messages": [{"role":"user","content":"..."},
                {"role":"assistant","content":"..."}]}
or:
  {"text": "already-rendered chat transcript"}

Assistant-only loss is used for `messages` when the chat template preserves the
prompt prefix. Otherwise it falls back to full-text loss for that example.

Requires GPU + peft + accelerate + bitsandbytes for QLoRA.
"""
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path


def print_dry_run(args: argparse.Namespace) -> None:
    print(json.dumps({
        "method": args.method.upper(),
        "base_model": args.base,
        "data": str(args.data),
        "out": args.out,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.grad_accum,
        "max_len": args.max_len,
        "lora": {"r": args.rank, "alpha": args.alpha, "dropout": args.dropout,
                 "target_modules": args.target_modules},
        "quantization": "4-bit NF4 + fp16/bf16 compute" if args.method == "qlora" else "none",
        "tokenizer": "base model tokenizer (not replacement my tokenizer.json)",
        "loss": "assistant-only when possible",
        "required_packages": ["torch(cuda)", "transformers", "peft", "accelerate"] + (
            ["bitsandbytes"] if args.method == "qlora" else []),
    }, indent=2, ensure_ascii=False))


def render_text(messages: list[dict[str, str]], tok, add_generation_prompt: bool) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def encode_messages(messages: list[dict[str, str]], tok, max_len: int) -> dict[str, list[int]]:
    """Return input_ids + assistant-only labels; train EVERY assistant turn.

    Multi-turn masking finds each assistant response separately. Prefix or
    tokenization-boundary mismatches raise instead of silently unmasking user
    or system tokens.
    """
    full = render_text(messages, tok, add_generation_prompt=False)
    full_ids = tok(full, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(full_ids)

    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        prefix = render_text(messages[:i], tok, add_generation_prompt=True)
        end = render_text(messages[: i + 1], tok, add_generation_prompt=False)
        prefix_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        end_ids = tok(end, add_special_tokens=False)["input_ids"]

        if end_ids[: len(prefix_ids)] != prefix_ids:
            raise ValueError(f"assistant {i}: rendered prefix is not tokenization-stable")
        if full_ids[: len(end_ids)] != end_ids:
            raise ValueError(f"assistant {i}: full conversation does not match rendered prefix")
        start = len(prefix_ids); stop = len(end_ids)
        labels[start:stop] = full_ids[start:stop]

    input_ids = full_ids[:max_len]
    labels = labels[:max_len]
    if not any(x != -100 for x in labels):
        raise ValueError("No assistant-only tokens after truncation/rendering")
    return {"input_ids": input_ids, "labels": labels}


def encode_row(row: dict, tok, max_len: int) -> dict[str, list[int]] | None:
    if row.get("messages"):
        return encode_messages(row["messages"], tok, max_len)
    if row.get("text"):
        ids = tok(row["text"], add_special_tokens=False)["input_ids"][:max_len]
        return {"input_ids": ids, "labels": list(ids)}
    return None


@dataclass
class PadCollator:
    pad_id: int
    def __call__(self, features: list[dict[str, list[int]]]) -> dict:
        import torch

        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, labels, attention = [], [], []
        for f in features:
            n = len(f["input_ids"]); pad = maxlen - n
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attention.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B")
    ap.add_argument("--data", type=Path, default=Path("data/conversations.jsonl"))
    ap.add_argument("--out", default="./roleplay-lora")
    ap.add_argument("--method", choices=["lora", "qlora"], default="qlora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.target_modules = [x.strip() for x in args.target_modules.split(",") if x.strip()]

    if args.dry_run or not args.data.exists():
        print_dry_run(args)
        return

    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:
        raise SystemExit(f"Missing GPU packages: {exc}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for LoRA/QLoRA training.")

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    if args.method == "qlora":
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.base, quantization_config=bnb, device_map="auto",
            attn_implementation="sdpa",
        )
        model = prepare_model_for_kbit_training(model)
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(
            args.base, dtype=dtype, device_map="auto", attn_implementation="sdpa",
        )

    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=args.target_modules,
    ))
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    encoded = [x for x in (encode_row(r, tok, args.max_len) for r in rows) if x]
    if not encoded:
        raise SystemExit("No valid rows. Need {'messages': [...]} or {'text': '...'}.")
    print(f"training examples: {len(encoded):,}; method={args.method}; base={args.base}")

    loader = torch.utils.data.DataLoader(
        encoded, batch_size=args.batch_size, shuffle=True, collate_fn=PadCollator(tok.pad_token_id)
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    device = next(model.parameters()).device
    global_step = 0
    opt.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i, batch in enumerate(loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            if i % args.grad_accum == 0 or i == len(loader):
                opt.step(); opt.zero_grad(set_to_none=True); global_step += 1
                print(f"epoch {epoch} step {i}/{len(loader)} opt_step {global_step} loss {loss.item()*args.grad_accum:.4f}")

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out)); tok.save_pretrained(str(out))
    (out / "training_meta.json").write_text(json.dumps(vars(args) | {"method": args.method}, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("Saved LoRA/QLoRA adapter + tokenizer to", out)


if __name__ == "__main__":
    main()
