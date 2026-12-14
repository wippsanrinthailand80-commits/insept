# insept V4 model card (short)

V4 uses the `ScratchGPT` architecture: dim 768, 12 layers, 12 heads (head_dim
64), vocabulary 65,636, untied output head, pre-norm LayerNorm, GELU. The V4
context length is **2048 tokens** (V3 was 512). Training data mixes the
combined QA + roleplay set `data/train_full.jsonl` with the QRaMola corpus so
the tokenizer/model still sees `Key=Base^Vowel(Tone)` lines, exactly like V3.

Training runs on a free Colab T4 with gradient checkpointing, FP16 autocast,
AdamW and a cosine schedule. Checkpoints are plain PyTorch files
(`{"model", "config", "params"}`) and load with `src/scratch_kv_cache.py`.

V4 ใช้ context length 2048 tokens, มิติ 768, 12 เลเยอร์, 12 heads และ vocab 65,636
ฝึกบน Colab T4 ด้วย gradient checkpointing + FP16 และผสมชุดข้อมูล QRaMola เหมือน V3
