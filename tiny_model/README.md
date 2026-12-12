# Tiny from-scratch model — DEMO ONLY

`model.pt` here contains **real weights trained from random initialization** on
this CPU. No pretrained weights were used.

## What it is

- ~1.45M parameters, 2-layer Transformer, 4,096-token BPE (its own small tokenizer)
- Trained on ~120k tokens sampled from `data/enriched_corpus.txt`
- Loss goes down during training; the weights are genuinely learned

## What it is NOT

- ❌ Not a roleplay assistant
- ❌ Not Thai-fluent
- ❌ Not comparable to Qwen/Gemma/Typhoon

At ~1M params and ~100k tokens, it can only produce broken, gibberish-like text.
That is expected — it demonstrates the from-scratch pipeline, not capability.
A useful assistant needs ~1B+ params, billions of tokens, and GPU compute.

## Files

- `tokenizer.json` — small 4,096-token BPE trained with the model
- `model.pt` — state_dict + config + final loss (load with `torch.load`)
- `train.log` — training output

## Load it

```python
import torch
ck = torch.load("tiny_model/model.pt", map_location="cpu", weights_only=True)
print(ck["params"], ck["final_loss"])
```
