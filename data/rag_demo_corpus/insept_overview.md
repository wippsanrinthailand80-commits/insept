# insept overview

`insept` is an experimental Thai + English scratch AI project. The model is a
decoder-only Transformer (`ScratchGPT`) trained from random initialization —
no pretrained weights, no LoRA, no Qwen base. It ships a custom byte-level BPE
tokenizer with 65,636 entries covering Thai, English, dialects and slang, plus
roleplay/emotion formatting (`[joy] *action* **markdown**`).

Honest limits: the published checkpoints are undertrained toys. Fluent,
factual answers are **not** guaranteed, and there is no production-grade
content safety. Use it for research and tooling experiments, not as a
production assistant. Everything is MIT-licensed project code; model and data
rights are not fully cleared.

`insept` คือโปรเจกต์ AI ทดลองภาษาไทย + อังกฤษ โมเดลสร้างจากศูนย์ (scratch)
ไม่ใช้ pretrained weights. คุณภาพคำตอบยังจำกัด และยังไม่มีการรับประกันความปลอดภัย
