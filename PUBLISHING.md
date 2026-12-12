# Publishing checklist — `insept`

**Current:** HF model is **public experimental-toy**; GitHub source repo remains **private**. Public scope is not “production ready”; license/provenance + safety checklist below is not cleared. Publishing means choosing which files + claims are safe to expose.

## Current verified
- Source repo: `https://github.com/wippsanrinthailand80-commits/insept`
- HF model: `https://huggingface.co/Jjanklsmom/insept`
- Artifacts on HF: `insept_FP16.gguf`, `insept_Q4_K_M.gguf`
- GitHub Release Q4_K_M: `insept-demo`
- No actual `ghp_`, `hf_`, `github_pat_`, `sk-`, private-key token patterns in tracked files.
- No `.env`, secret, credential files tracked.
- Regression tests passed.
- Model name `insept`, GGUF `general.name=insept`, architecture `gpt2`, 149 tensors, context 256.
- FP16 GGUF 376,921,248 bytes; Q4_K_M 129,286,016 bytes. Both converted from same **toy** checkpoint.
- Source `LICENSE` = MIT for project work; HF `license=other` pending review.

## Must resolve before public
- [ ] **Model quality:** current output is gibberish, not a useful roleplay assistant; publish honestly as **experimental toy**, not a real model.
- [ ] **Checkpoint provenance:** salvaged checkpoint; `head.weight` injected/tied; `tok.weight` + recovered tensors; no faithful complete checkpoint; verify every saved tensor.
- [ ] **Data provenance + license:** original Thai list, harvested Thai + English + slang, synthetic poems/compounds/dialogue. Confirm permissions, attribution, source licenses (e.g. any CC-BY-SA / dictionary source requirements). MIT project license does not clear third-party data or model rights.
- [ ] **Content check:** source vocab + model output aren’t safety-filtered. Separate `mature` opt-in in dictionary isn’t model safety. Scan + filter profanity/explicit/unwanted output; add moderation for production.
- [ ] **Safety evaluation:** roleplay persona + TH/EN outputs + injection tests + unsafe completions + harassment + mature policy + minors + scams/self-harm etc.
- [ ] **Accuracy evaluation:** real Thai + English + slang + emotion + formatting + QRaMola + KV tests; held-out real conversations. Current tests only test pipeline mechanics, not generated fluency.
- [ ] **Model card accuracy:** don’t imply trained quality, full checkpoint, safety, long context, emotion reliability, QRaMola understanding. Context is 256; KV doesn’t expand it.
- [ ] **Choose artifact(s):** FP16 larger, Q4_K_M balanced, Q2_K only separate local; don’t claim quality order without eval. Same toy checkpoint, not separate merged models.
- [ ] **Choose visibility:** public **experimental** vs public **real model** vs private.
- [ ] **Name + repo ids:** `insept`, GitHub owner `wippsanrinthailand80-commits`, HF `Jjanklsmom`.
- [ ] **README quickstart:** correct `llama-server` path + context + output warnings + install + license + model name + stop commands.

## Commands (only after checklist + confirmation)

### Hugging Face
```python
from huggingface_hub import HfApi
api = HfApi(token=YOUR_HF_TOKEN)   # don't paste secrets into committed files
api.update_repo_settings(
    repo_id="Jjanklsmom/insept",
    repo_type="model",
    private=False,
)
```
Optional `gated="auto"` / `gated="manual"` for restricted public access. Don’t use public + no safety for production.

### GitHub
```bash
# Prefer `gh repo edit --visibility public` after review.
curl -sS -X PATCH \
  -H "Authorization: Bearer ${GH_TOKEN}" \
  -H "Accept: application/vnd.github+json" \
  https://api.github.com/repos/wippsanrinthailand80-commits/insept \
  --data '{"private":false}'
```
Keep token in environment; don’t commit it.

## Experimental-toy public release (only if intentionally accepting above)
```text
Title: insept (experimental toy GGUF; not a real assistant)
License: other / review source + model rights
Artifact: insept_Q4_K_M.gguf or insept_FP16.gguf
Warnings: gibberish possible, no safety filter, no real conversation, no long context, salvaged checkpoint, no explicit-content promise verified
```
