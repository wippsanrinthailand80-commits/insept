#!/usr/bin/env python3
"""Build a SEED corpus for tokenizer training.

IMPORTANT: The Thai file you supplied is a *word list* (~61k isolated words),
not a corpus of sentences/dialogue. Subword tokenizers learn merge patterns
from text, so we turn the word list into a seed corpus by:

  1. keeping every word on its own line (teaches individual word subwords),
  2. generating pseudo-Thai runs by joining random words WITHOUT spaces
     (real Thai has no inter-word spaces), so the tokenizer learns to split
     continuous Thai text into subwords,
  3. adding bilingual roleplay-style dialogue templates (teaches punctuation,
     dialogue markers, code-switching, and control tokens).

This is a tokenizer-training corpus only -- it is NOT enough to train a
language model. See README.md for the realistic model path.
"""
import argparse
import random
from pathlib import Path

# Short, natural Thai lines (used verbatim + with a persona name substituted).
THAI_LINES = [
    "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง",
    "สวัสดีค่ะ ยินดีที่ได้รู้จักนะ",
    "เธอชื่ออะไร? มาจากที่ไหน?",
    "ฉันชื่อ{name} ยินดีที่ได้รู้จัก",
    "อย่ากลัวนะ ฉันจะไม่ทำร้ายเธอ",
    "เธอเป็นใคร ทำไมถึงมาที่นี่?",
    "เราไปเดินเล่นด้วยกันไหม?",
    "ฉันคิดถึงเธอมากเลยรู้ไหม",
    "*ยิ้ม* ฉันรอเธอมาตั้งนานแล้ว",
    "*หัวเราะ* เธอพูดตลกจริง ๆ",
    "วันนี้อากาศดีมากเลยใช่ไหม",
    "เธอชอบอะไร? บอกฉันหน่อย",
    "ขอโทษนะ ฉันไม่ได้ตั้งใจ",
    "ไม่เป็นไรครับ ฉันเข้าใจ",
    "ช่วยบอกทางไปstationให้หน่อยได้ไหม",
    "ฉันเหนื่อยมาก อยากพักสักเดี๋ยว",
    "แล้วเธอจะทำอะไรต่อไป?",
    "ฉันอยู่ที่นี่เพื่อช่วยเธอ",
    "ขอบคุณมากนะ ที่ช่วยฉันวันนี้",
    "ราตรีสวัสดิ์ ฝันดีนะ",
    "เธอ看起来เหนื่อยมาก เหมือนไม่ได้นอน",
    "decha ฉันมีเรื่องจะบอกเธอ",
    "เอาล่ะ มาเริ่มกันเถอะ",
    "เธอแน่ใจไหมว่าจะทำแบบนี้?",
    "ฉันเชื่อในตัวเธอ",
    "*กอด* ทุกอย่างจะดีขึ้นเอง",
    "อย่าไป fears เรื่องนั้นเลย",
    "เราเจอกันอีกนะ แล้วค่อยคุยกัน",
    "ฉันจะรอเธอที่นี่เสมอ",
    "โอเค ตกลงตามที่เธอว่าครับ",
]

EN_LINES = [
    "Hello! How are you today?",
    "Hi there, I'm {name}. Nice to meet you.",
    "*smiles softly* I've been waiting for you.",
    "*laughs* You're hilarious, you know that?",
    "What's your name? Where are you from?",
    "Don't be afraid, I won't hurt you.",
    "Would you like to go for a walk with me?",
    "I've missed you so much, did you know?",
    "I'm sorry, I didn't mean to do that.",
    "It's okay, I understand completely.",
    "What do you like to do in your free time?",
    "I'm so tired, I just want to rest for a bit.",
    "So what are you going to do next?",
    "I'm here to help you, whatever you need.",
    "Thank you so much for helping me today.",
    "Good night, sweet dreams.",
    "*hugs you* Everything will be fine, I promise.",
    "Are you sure you want to do this?",
    "I believe in you, you can do it.",
    "Let's start then, shall we?",
    "I'll be waiting for you right here.",
    "Okay, I agree with you.",
    "It's a beautiful day, isn't it?",
    "You look tired, did you sleep well?",
    "We'll meet again soon, take care.",
]

PERSONAS = ["อารี", "นัท", "มิก", "เจน", "Aria", "Mira", "Kai", "Leo", "Som", "Ploy"]
THAI_PUNCT = ["", "", ".", "!", "?", "...", "  "]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thai-vocab", type=Path, default=Path("data/thai_vocab_all.txt"))
    ap.add_argument("--english-vocab", type=Path, default=Path("data/english_vocab_30000.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/seed_corpus.txt"))
    ap.add_argument("--pseudo-thai-lines", type=int, default=8000)
    ap.add_argument("--dialogue-lines", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    thai = [w.strip() for w in args.thai_vocab.read_text(encoding="utf-8").splitlines() if w.strip()]
    english = [w.strip() for w in args.english_vocab.read_text(encoding="utf-8").splitlines() if w.strip()]
    rng = random.Random(args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        # 1. Each Thai word on its own line.
        for w in thai:
            f.write(w + "\n")

        # 2. Pseudo-Thai: join words with no spaces, like real Thai writing.
        for _ in range(args.pseudo_thai_lines):
            n = rng.randint(6, 18)
            run = "".join(rng.choice(thai) for _ in range(n))
            f.write(run + rng.choice(THAI_PUNCT) + "\n")

        # 3. Each English word on its own line.
        for w in english:
            f.write(w + "\n")

        # 4. Bilingual roleplay-style dialogue lines.
        for _ in range(args.dialogue_lines):
            name = rng.choice(PERSONAS)
            if rng.random() < 0.5:
                f.write(rng.choice(EN_LINES).format(name=name) + "\n")
            else:
                f.write(rng.choice(THAI_LINES).format(name=name) + "\n")

    size_mb = args.out.stat().st_size / 1_000_000
    print(f"Wrote {args.out} ({size_mb:.2f} MB)")
    print(f"  Thai words: {len(thai)} | English words: {len(english)}")
    print(f"  pseudo-Thai lines: {args.pseudo_thai_lines} | dialogue lines: {args.dialogue_lines}")


if __name__ == "__main__":
    main()
