#!/usr/bin/env python3
"""Compare our tokenizer's token count against Qwen2.5's tokenizer on Thai.

Qwen2.5 is a strong multilingual baseline. Fewer tokens for the same text =
better compression (cheaper inference, more context).
"""
import argparse
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

QWEN_URL = "https://huggingface.co/Qwen/Qwen2.5-0.5B/resolve/main/tokenizer.json"

SAMPLES = [
    ("thai", "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง ฉันคิดถึงเธอมากเลยรู้ไหม"),
    ("thai", "เธอเป็นใคร ทำไมถึงมาที่นี่? อย่ากลัวนะ ฉันจะไม่ทำร้ายเธอ"),
    ("thai", "กันยายน overlooking ทะเลสาบ นี้มีทิวทัศน์ที่สวยงามมาก"),
    ("english", "Hello! How are you today? I've been waiting for you."),
    ("mixed", "สวัสดีครับ I'm Aria, nice to meet you ฉันชื่ออารี"),
    ("emoji", "สวัสดีครับ 😊 วันนี้ดีใจมากครับ 💕"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--baseline", type=Path, default=Path("data/baseline_qwen_tokenizer.json"))
    ap.add_argument("--report", type=Path, default=Path("tokenizer/benchmark_report.txt"))
    args = ap.parse_args()

    if not args.baseline.exists():
        print(f"Downloading Qwen2.5 tokenizer -> {args.baseline} ...")
        urllib.request.urlretrieve(QWEN_URL, str(args.baseline))

    ours = Tokenizer.from_file(str(args.ours))
    base = Tokenizer.from_file(str(args.baseline))
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s)
        lines.append(s)

    log(f"Ours : byte-level BPE, vocab {ours.get_vocab_size()}")
    log(f"Qwen2.5: vocab {base.get_vocab_size()}")
    log()
    log(f"{'lang':8} {'chars':>6} {'ours':>6} {'qwen':>6} {'ours/qwen':>10}")
    log("-" * 40)

    ratios = []
    for lang, text in SAMPLES:
        a = len(ours.encode(text, add_special_tokens=False).ids)
        b = len(base.encode(text, add_special_tokens=False).ids)
        r = a / max(b, 1)
        ratios.append(r)
        log(f"{lang:8} {len(text):6d} {a:6d} {b:6d} {r:10.2f}")

    log()
    log(f"Average ours/Qwen token ratio: {sum(ratios)/len(ratios):.2f}")
    log("Ratio < 1 means our tokenizer uses fewer tokens (better compression).")
    log("Note: Qwen has a much larger vocab (151k) and was trained on far more data,")
    log("so this is a tough baseline -- smaller is still a useful signal.")
    log("Caveat: our tokenizer was trained on the supplied Thai word list, so common")
    log("Thai words are in-domain; expect a somewhat worse ratio on unseen text.")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.report}")


if __name__ == "__main__":
    main()
