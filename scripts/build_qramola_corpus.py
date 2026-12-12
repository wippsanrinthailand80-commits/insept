#!/usr/bin/env python3
"""Generate valid QRaMola corpus lines for tokenizer/model training.

Uses src.qramola_kv.QRamolaPair / render_qramola so every emitted line is
parseable by the project's own QRaMola rules:
  Key=Base^Vowel(Tone), '|' separated, Base 0-9, Vowel code, Tone 0-26 (Thai).
Deterministic. Optionally mixes in Thai/English gloss lines for context.
"""
import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from qramola_kv import QRaMolaPair, render_qramola

KEYS = ["k1", "k2", "k3", "k4", "k5", "k6", "s1", "s2", "b1", "b2"]
GLOSS_TH = [
    "บทกวีหนึ่งบทที่{รัก}", "คำว่า{รัก}หมายถึงความรู้สึกถึงใจ",
    "{เธอ}เป็นคำแทนนามสรรพนาม", "ดวงใจของ{เธอ}สั่นidad",
    "คำถามนี้{ไม่มี}คำตอบ", "ความหมายของ{k1}คือความรัก",
    "ธรรมชาติรอบตัว{เธอ}งดงาม", "เสียง{k1}ดังขึ้นในยาม{dynamic}",
    "ความรู้สึก{k2}ช่างสวยงาม", "คำตอบคือ{k3}",
]
GLOSS_EN = [
    "the meaning of {word} is {mean}", "a question about {word} and {mean}",
    "in context, {word} refers to {mean}", "the answer is simply {mean}",
    "{word} and {mean} belong together", "this line glosses {word}",
]


def gen_line(rng: random.Random) -> str:
    n = rng.randint(2, 6)
    pairs = [
        QRaMolaPair(
            key=rng.choice(KEYS[:6]),
            base=rng.randint(0, 9),
            vowel=rng.randint(1, 4),
            tone=rng.randint(0, 26),
        )
        for _ in range(n)
    ]
    return render_qramola(pairs, explicit_empty_tone=(n % 3 == 0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/qramola_corpus.txt"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for i in range(args.n):
            # Alternate: pure QRaMola line, and QRaMola + gloss line
            if i % 3 == 0:
                line = gen_line(rng)
                gloss = rng.choice(GLOSS_TH).format(**{
                    "รัก": "ความรัก", "เธอ": "เธอ", "ไม่มี": "ไม่มี",
                    "k1": "ความหมาย", "k2": "ความรัก", "k3": "ความสวยงาม",
                    "dynamic": "เช้า",
                })
                f.write(f"{line} {gloss}\n")
            else:
                f.write(gen_line(rng) + "\n")
    print("wrote", args.n, "QRaMola lines to", args.out)


if __name__ == "__main__":
    main()