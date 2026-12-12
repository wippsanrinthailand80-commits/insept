#!/usr/bin/env python3
"""Evaluate the trained tokenizer: efficiency + lossless round-trip."""
import argparse
from pathlib import Path

from tokenizers import Tokenizer

SAMPLES = [
    ("thai", "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง ฉันคิดถึงเธอมากเลยรู้ไหม"),
    ("thai", "เธอเป็นใคร ทำไมถึงมาที่นี่? อย่ากลัวนะ ฉันจะไม่ทำร้ายเธอ"),
    ("thai", "กันยายน overlooking ทะเลสาบ นี้มีทิวทัศน์ที่สวยงามมาก"),
    ("english", "Hello! How are you today? I've been waiting for you."),
    ("english", "*smiles softly* Are you sure you want to do this?"),
    ("mixed", "สวัสดีครับ I'm Aria, nice to meet you ฉันชื่ออารี"),
    ("mixed", "Let's go เดินเล่นด้วยกันกันเถอะ okay?"),
    ("emoji", "สวัสดีครับ 😊 วันนี้ดีใจมากครับ 💕"),
    ("emotion", "[joy] *ยิ้มกว้าง* **สวัสดี!**"),
    ("image", "![สวนในยามเช้า](garden.png) <|image|> สวนในยามเช้า"),
    ("markdown", "**ข้อความสำคัญ** _เน้น_ > คำพูด <|markdown|>"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--thai-vocab", type=Path, default=Path("data/thai_vocab_all.txt"))
    ap.add_argument("--report", type=Path, default=Path("tokenizer/eval_report.txt"))
    args = ap.parse_args()

    tok = Tokenizer.from_file(str(args.tokenizer))
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s)
        lines.append(s)

    log(f"Vocab size: {tok.get_vocab_size()}")
    log()
    log(f"{'lang':8} {'chars':>6} {'bytes':>6} {'tokens':>7} {'chars/tok':>10}  roundtrip")
    log("-" * 58)
    for lang, text in SAMPLES:
        enc = tok.encode(text, add_special_tokens=False)
        rt = tok.decode(enc.ids, skip_special_tokens=False)
        ok = "OK" if rt == text else "FAIL"
        log(f"{lang:8} {len(text):6d} {len(text.encode('utf-8')):6d} {len(enc.ids):7d} "
            f"{len(text)/max(len(enc.ids),1):10.2f}  {ok}")

    log()
    log("--- Example pieces ---")
    for _, text in SAMPLES[:1] + SAMPLES[3:4]:
        enc = tok.encode(text, add_special_tokens=False)
        log(f"TEXT : {text}")
        log(f"PIECES: {enc.tokens}")

    # Average subword cost across the Thai vocabulary.
    if args.thai_vocab.exists():
        words = [w.strip() for w in args.thai_vocab.read_text(encoding="utf-8").splitlines() if w.strip()]
        words = words[:2000]
        costs = [len(tok.encode(w, add_special_tokens=False).ids) for w in words]
        log()
        log(f"Thai vocab sample: {len(words)} words, avg {sum(costs)/len(costs):.2f} tokens/word, "
            f"max {max(costs)}, min {min(costs)}")

    log()
    log("Note: higher chars/token = better compression. Byte-level pieces can look garbled")
    log("but they decode losslessly (roundtrip = OK).")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved report to {args.report}")


if __name__ == "__main__":
    main()
