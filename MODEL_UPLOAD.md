# `insept` model upload

## What this is
**`insept`** = real weights converted from my `ScratchGPT` checkpoint to a single-file **GGUF** for `llama.cpp`, but still a **toy / not a usable assistant**. Trained from scratch on ~735k synthetic + word-list + poem/template + synthetic conversation tokens, not real conversation. `SEQ=256`. No pretrained weights. No LoRA. No faithful complete full checkpoint. Checkpoint had `head.weight` injected/tied + recovered `tok.weight` + other recovered tensors in salvaged form; exact remote full checkpoint wasn’t retrieved. No content safety filter. No evaluation on real roleplay quality.

## Single-file artifacts
```text
insept_FP16.gguf     376,921,248 bytes   FP16/F32 mixed GGUF, no quantization   (root project; HF upload)
release/insept_Q4_K_M.gguf   129,286,016 bytes   preferred quality/size balance
release/insept_Q2_K.gguf      96,929,088 bytes   smallest tested single GGUF
```
GGUF `general.name=insept`, architecture `gpt2`, **149 tensors**, context `256`, custom tokenizer **65,636**, FP16 source converted + quantized. Q4_K_M = `Q4_K` mostly + `Q6_K` pieces; Q2_K more aggressive.

SHA256:
```text
FP16    da68bf9c77c9d19f00a3c6d328b4888ca8b0b3e51276c562b46b945c7185edc1
Q4_K_M  454439acda1c0a1476425ee78fb333312c7682e3c0f99ae0c7bb7aa8946274cb
Q2_K    5436fc2c938307d9fc2aa40bb850f4cba92520c80e686287b692b624062f7c68
```
(Recompute after rebuild; patching `general.name` byte length didn’t change file size.)

No need to combine Q4_K_M + Q2_K; choose **one**. They aren’t separate checkpoints merged; both are quantizations of the same converted checkpoint. Other checkpoints aren’t compatible with this architecture. LoRA adapters wouldn’t make this checkpoint fluent.

## Run
```bash
LLBIN=/data/data/com.termux/files/usr/lib/ollama   # or llama.cpp build
LD_LIBRARY_PATH="$LLBIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$LLBIN/llama-server" -m release/insept_Q4_K_M.gguf -c 256 --port 18080

curl -sS http://127.0.0.1:18080/completion \
  -H 'content-type: application/json' \
  --data '{"prompt":"สวัสดีครับ","n_predict":30}'
```

## GitHub
### Option A (recommended): source repo on GitHub + weights on Hugging Face later
```bash
git init
git add . ':(exclude)release/*.gguf'   # keep huge weights out of Git
git commit -m "insept tokenizer + scratch formatting + export pipeline"
git remote add origin YOUR_GITHUB_REPO
git push -u origin main
```
Later upload `release/insept_Q4_K_M.gguf` or Q2_K to HF. Reference it from README/MODEL_UPLOAD; no need duplicate in Git.

### Option B: same repo with Git LFS
```bash
git lfs install
git lfs track "*.gguf"        # .gitattributes already has this
git add .gitattributes release/insept_Q4_K_M.gguf
git add .
git commit -m "insept + quantized GGUF"
git remote add origin YOUR_GITHUB_REPO
git push -u origin main
```
`.gitattributes` marks `*.gguf` for **Git LFS**. Without LFS, GitHub regular repo rejects files over per-file size limits. Even Q2_K needs verification against your GitHub upload mode; **GitHub web upload has smaller limits than Git push**, and LFS storage/bandwidth is separate. Choose Q2_K if you truly need no LFS + regular Git + per-file size, but it doesn’t guarantee web upload or repo quota.

- `Q4_K_M` 129.3 MB = **needs LFS** for GitHub 100MB per-file limit.
- `Q2_K` 96.9 MB = **may fit** regular per-file limit (96,929,088 bytes < 100,000,000 and < 104,857,600), but **Git LFS recommended**.
- Colab trained files on `/content` must be downloaded/saved + committed **before `colab stop`, session delete, or idle timeout**. Colab isn’t persistent.
- Keep `MODEL_CARD.md`, `FORMAT.md`, `LICENSE`, tokenizer source + generated samples.

### If trained on Colab
```bash
# on Colab runtime
!cp /content/roleplay-lora ...   # adapter, OR
!cp /content/scratch_285m_800.pt ...  # scratch checkpoint, OR
!cp /content/roleplay_model.gguf ...  # converted single GGUF
```
Download to local, `git add` accordingly. **LoRA adapter** is usually what you push for fine-tuned pretrained base; base stays referenced (e.g. base model name); merge + quantize GGUF only for final inference. Don’t push both adapter + full base unless needed.

## License + safety
Project code + generated artifacts currently `LICENSE` MIT in repo, but production release needs a clear model card: data provenance + consent, original source licenses, generated synthetic vs real data, intended use, limitations, safety + `mature` policy, unsafe output filtering, language + bias notes. **No explicit content** intentionally added. Mild `mature` roleplay is opt-in separately in dictionary; don’t mislabel.

## Fix currently incomplete `export_scratch_to_gguf.py`
Repo exporter exists; it converts `scratch_large_model_salvaged.pt` → GGUF but doesn’t set `general.name=insept` by itself. Manual verified output above has it patched. Rebuild scripts can name temp HF dir `insept`; check emitted `general.name`, and print actual byte size with `os.path.getsize`, not `ls` estimates.
