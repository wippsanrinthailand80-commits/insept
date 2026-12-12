# `insept` Mixture-of-Experts — output-level, not checkpoint merging

## Scope
**Implemented:** query-conditioned learned router between **two frozen checkpoint experts** sharing tokenizer + full output vocabulary. Combine **logits**, not internal weights.  
**Not implemented:** physical checkpoint merge; hidden-size matching; transformer `MoEFFN`; sparse top-k internal experts; joint expert training; router auxiliary load balancing.  
**Quality:** real original + Q&A tests generated toy output; no improvement claim; no production safety + factual eval.

## Checkpoints
```text
Expert A original: vocab=65,636 dim=768 layers=12 seq=256 params=186,069,504
Expert B Q&A     : vocab=65,636 dim=512 layers=8  seq=512 params=92,693,504
```
Different `dim`, `layers`, `seq`; can’t merge `.pt`. FP16/Q4 original GGUF + Q&A raw checkpoint aren’t same model. `checkpoint_compatible` verified shared vocab `true`, `shared_state_merge_possible=false`.  

**Required checkpoint type:** `MoEOutput` accepts raw `ScratchGPT` checkpoints `.pt` whose state strictly loads into `ScratchGPTKV`, **not** `llama.cpp` GGUF.  
On HF, `insept_FP16.gguf` + `insept_Q4_K_M.gguf` can run in `llama.cpp`, but can’t plug into `MoEOutput`. Original `ScratchGPT` `.pt` + HF `insept_QA_scratch_93m.pt` can, if retrieved.  

## `src/moe.py`
- `MoEOutput(checkpoint_a, checkpoint_b, router_checkpoint=None, device=None, mode="soft")`
- `mode="soft"` weighted output logits
- `mode="top1"` choose expert
- `router_choice` not needed; router `query`
- `router_weights(query)`
- `generate_ids(ids, query_for_router, max_new_tokens, temperature)`
- `generate_text(query, tokenizer, max_new_tokens, temperature, system_prompt)`
- `PromptRouter`: `feature_dim=12`, `num_experts=2`, neutral zeros, `weights`, `save`, `load`
- `FEATURE_NAMES`, `prompt_features`
- `combine_experts(logits_a, logits_b, weights, mode)`
- `train_router(router, rows, epochs, lr, seed)`
- `preferred_expert`, `query_of`, `token_f1`

Query features: prompt length, Thai ratio, ASCII ratio, question marks + words, emotion/action, QRaMola, code, roleplay, context, long prompt, mixed language.  

Separate KV caches + positions + contexts. No KV merging + no embedding merge. No stop-token handling in `MoEOutput.generate_ids`; caller must trim. `top1` still computes both experts in this implementation; it's output choice, not compute savings. `render_chat` used by `generate_text`.  

## Train router only
```bash
python3 scripts/train_moe_router.py \
  --data data/moe_router_preferences.jsonl \
  --out insept_moe_router.pt \
  --epochs 300
```
Smoke `python3 scripts/train_moe_router.py --demo`. Demo synthetic checkpoint/router only.  

### Real labels
```jsonl
{"query":"...", "preferred_expert":"a"}
{"query":"...", "preferred_expert":"original"}
{"query":"...", "preferred_expert":"b"}
{"query":"...", "preferred_expert":"qa"}
```
### Scored outputs
```jsonl
{"query":"...", "prediction_a":"...", "prediction_b":"...", "reference":"..."}
```
Target=1 if B token F1 > A token F1 else 0; human/correctness eval can replace rough score. `preferred_expert` / `preferred` overrides. No real `insept_moe_router.pt` published; only synthetic `/tmp` demo tested.  

### Use
```python
from src.moe import MoEOutput
from tokenizers import Tokenizer

tok = Tokenizer.from_file("tokenizer.json")
moe = MoEOutput(
    original_checkpoint,
    qa_checkpoint,
    router_checkpoint="insept_moe_router.pt",
    mode="soft",
)
answer, expert_weights = moe.generate_text("What is 2 + 2?", tok, max_new_tokens=60)
```
## Dual simpler combinations `src/dual_model.py`
- `ensemble` fixed weighted mixture
- `vocab_split` output vocabulary sharding
- `router` manual expert choice  
MoE differs: **learned query-conditioned router**.  

## Verification
- **21 project tests passed**, including 4 `test_moe.py` + dual + Q&A + QRaMola + formatting.
- `combine_experts`, weighted `[1,0]`, `[0,1]`, `[.5,.5]`, `top1`, query router train/save/load, output-score `token_f1`, actual checkpoint shared vocab checks.
- Real original + `insept_QA_scratch_93m.pt`; untrained router `[.5,.5]`; generated output `otttt...`, not improved.
- Synthetic demo router trained on tiny synthetic labels only.  

## What would make proper MoE work
```text
matching hidden_size OR adapters
shared embeddings/output OR separate expert adapters
MoEFFN inside one or more transformer blocks
top-k dispatch + renormalize weights
router aux load balancing + expert utilization tracking
joint scratch / Q&A experts trained from random init OR existing matching checkpoints loaded
expert + router checkpoint save + strict load + conversion
real generated Q&A + emotion + QRaMola + safety + hallucination + language + context evaluation
```
