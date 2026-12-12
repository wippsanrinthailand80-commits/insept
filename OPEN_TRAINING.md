# Open training kit — `insept` V4

V4 is open for **LoRA**, **QLoRA**, **fine-tuning**, and **pre-training**. No
proprietary format, no required framework, no gated tokens.

## Model

```text
architecture   ScratchGPT (decoder-only Transformer)
dim            768
layers         12
heads          12 (head_dim 64)
seq/context    2048   ← V4 is V3 with longer context (V3 = 512)
vocab          65,636 (v2, byte-level BPE, TH+EN incl. dialects)
position       learned absolute embeddings (extend for longer context)
output head    untied
prompts        data/prompts/prompts.json (user-extensible)
```

Config: `configs/insept_v4.json`.

## Checkpoint format (open)

The checkpoint is a plain PyTorch file:

```python
torch.load("insept_qa.pt", weights_only=True)
# {"model": state_dict, "config": {...}, "params": int, "final_loss": float, ...}
```

State-dict keys use the same layout as `scripts/train_1b_from_scratch.py` /
`scripts/export_any_scratch_to_gguf.py`, so existing tooling keeps working:

```text
tok.weight, pos.weight, blocks.N.norm1.*, blocks.N.attn.*, blocks.N.norm2.*,
blocks.N.ff.0.*, blocks.N.ff.2.*, ln.*, head.weight
```

## 1) Pre-train (full training, from scratch)

```bash
python3 scripts/train_from_scratch_gpu_large.py \\
  --tokenizer tokenizer/tokenizer.json \\
  --corpus data/seed_corpus.txt data/enriched_corpus.txt \\
  --seq 2048 --steps 5000
```

## 2) Fine-tune / LoRA / QLoRA

`scripts/train_lora.py` — standalone, no TRL:

```bash
python3 scripts/train_lora.py \\
  --base Qwen/Qwen2.5-1.5B \\
  --data data/train_full.jsonl \\
  --method qlora \\
  --epochs 3
```

For `ScratchGPT` checkpoints, wrap the blocks with your own LoRA modules —
the layout is documented above, so `peft`-style adapters apply directly.

## 3) Assistant-only supervision

`scripts/build_thai_qa_dataset.py` and `scripts/build_roleplay_dataset.py`
emit `messages` schema; `scripts/chat_masking.py`-style mapping marks only
assistant spans so prompts do not add loss.

## 4) Custom prompts

Add a template in `data/prompts/prompts.json`:

```json
"my_persona": {"system": "คุณเป็น..., ใช้ [emotion] emoji", "user": "", "vars": {}}
```

```python
from prompts import PromptLibrary
sys_, user_ = PromptLibrary().render("my_persona", persona="Aria")
```

No retraining needed.

## License

MIT (see `LICENSE`). Datasets carry their own upstream licenses:
Thai QA derives from `SuperAI2-Machima/ThaiQA_LST20` (MIT) and
`google/xquad` `xquad.th` (CC BY-SA 4.0). Review before commercial use.