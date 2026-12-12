#!/usr/bin/env python3
"""Generate an ENRICHED tokenizer-training corpus from the Thai word list.

Goal: expose the tokenizer (and, later, a fine-tuned model) to far more word
combinations than isolated dictionary entries, without pretending the result
is real literature or real conversation.

Generated content:
  1. Thai/English compounds  -- novel combinations of dictionary words
  2. Thai poems              -- 4-line stanzas with a shared rhyme ending,
                                built from dictionary words
  3. Expressive roleplay     -- emotion tags, emojis, markdown, actions,
                                image markdown, TH + EN + code-switching

IMPORTANT: Poems here are mechanical word-composition exercises. They teach
subword boundaries and vocabulary combinations; they do NOT teach real Thai
grammar or poetic quality. Real text is still needed for a good model.
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

from emoji_set import EMOJIS

TH_POEM_TEMPLATES = [
    "{a}ในยาม{r1}\n{c}ลอยมาตาม{r2}\n{e}ทำให้{r3}\n{g}อยู่เคียง{r4}",
    "เมื่อ{a}มากระทบ\n{d}ก็ผลอยไป\n{f}ยังคงอยู่\n{h}ไม่เคยคลา",
    "{a}ส่งกลิ่น{r1}\n{c}ซอนใน{r2}\n{e}เป็น{r3}\n{g}ถึง{r4}",
    "ใน{r1}ของ{a}\nใน{r2}ของ{c}\nใน{r3}ของ{e}\nใน{r4}ของ{g}",
    "{a}กับ{r1}\n{c}กับ{r2}\n{e}กับ{r3}\n{g}กับ{r4}",
]

TH_EMOTION_LINES = {
    "joy": ["[joy] *ยิ้มกว้าง* **สวัสดี{name}!** ดีใจมากที่ได้เจอ 😊",
            "[joy] วันนี้เป็นวันที่ดีจริง ๆ นะ 😄"],
    "love": ["[love] *กอดแน่น* ฉันคิดถึงเธอตลอดเลย 💕",
             "[love] ฉันชอบเธอมาก รู้ไหม 🥰"],
    "sad": ["[sad] ...ฉันเสียใจนะ 🥺", "[sad] *ก้มหน้า* ไม่รู้จะพูดยังไงดี 😢"],
    "shy": ["[shy] *เขิน* เธออย่ามองฉันแบบนั้นเลย 🤭", "[shy] อ๊าา... ฉันไม่กล้าพูด 😳"],
    "playful": ["[playful] *แกล้งทำ* เชื่อฉันเหรอ~ 😜", "[playful] มาเล่นด้วยกันไหมเนี่ย 😝"],
    "calm": ["[calm] *หายใจลึก* ทุกอย่างจะดีขึ้นเอง 😌", "[calm] นั่งพักสักเดี๋ยวนะ ✨"],
    "surprise": ["[surprise] เอ๊ะ! เธอมาทำอะไรที่นี่ 😳", "[surprise] ไม่คิดเลยว่าจะเจอเธอ 🤯"],
    "curious": ["[curious] เธอชอบอะไรเหรอ บอกฉันหน่อย 🤔", "[curious] อยากรู้จักเธอให้มากขึ้น"],
    "anger": ["[anger] ฉันโกรธมากนะ รู้ไหม 😤", "[anger] *ขมวดคิ้ว* อย่าทำแบบนั้นอีก"],
    "fear": ["[fear] *ตัวสั่น* ฉันกลัว... 😰", "[fear] อย่าไปทางนั้นเลย อันตราย"],
    "proud": ["[proud] ทำได้ดีมากเลย ยินดีด้วย 🎉", "[proud] ภูมิใจในตัวเองนะ 💪"],
    "neutral": ["[neutral] สวัสดีครับ วันนี้เป็นอย่างไรบ้าง", "[neutral] แล้วเธอจะทำอะไรต่อไป?"],
}

EN_EMOTION_LINES = {
    "joy": ["[joy] *smiles brightly* **Hi {name}!** I'm so happy to see you 😊"],
    "love": ["[love] *hugs you* I've missed you so much 💕"],
    "sad": ["[sad] ...I'm so sorry 🥺"],
    "shy": ["[shy] *blushes* Don't look at me like that 🤭"],
    "playful": ["[playful] *teases* Do you really believe that? 😜"],
    "calm": ["[calm] *breathes in* Everything will be fine 😌"],
    "surprise": ["[surprise] Wait, what are you doing here? 😳"],
    "curious": ["[curious] What do you like? Tell me 🤔"],
    "anger": ["[anger] I'm really angry right now 😤"],
    "fear": ["[fear] *shivers* I'm scared... 😰"],
    "proud": ["[proud] You did great! Congratulations 🎉"],
    "neutral": ["[neutral] Hello, how are you today?", "[neutral] So what happens next?"],
}

TH_IMAGE_ALTS = ["สวนในยามเช้า", "แสงไฟในเมือง", "ทะเลยามเย็น", "หนังสือเก่า", "ดอกไม้บาน", "ฝนตกหน้าต่าง"]
EN_IMAGE_ALTS = ["a garden at dawn", "city lights at night", "the sea at sunset", "an old library", "flowers blooming", "rain on the window"]
MARKDOWN_BITS = ["**{w}**", "_{w}_", "> {w}", "- {w}", "`{w}`"]


def rhyme_buckets(words: list[str], key_len: int = 2) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = defaultdict(list)
    for w in words:
        if len(w) >= key_len + 1:
            buckets[w[-key_len:]].append(w)
    return {k: v for k, v in buckets.items() if len(v) >= 20}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thai-vocab", type=Path, default=Path("data/thai_vocab_all.txt"))
    ap.add_argument("--english-vocab", type=Path, default=Path("data/english_vocab_30000.txt"))
    ap.add_argument("--out", type=Path, default=Path("data/enriched_corpus.txt"))
    ap.add_argument("--compounds", type=int, default=30000)
    ap.add_argument("--poems", type=int, default=4000)
    ap.add_argument("--expressive-lines", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    thai = [w.strip() for w in args.thai_vocab.read_text(encoding="utf-8").splitlines() if w.strip()]
    english = [w.strip() for w in args.english_vocab.read_text(encoding="utf-8").splitlines() if w.strip()]
    rng = random.Random(args.seed)
    buckets = rhyme_buckets(thai)
    bucket_keys = list(buckets)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        # 1. Novel compounds (Thai: no spaces; English: joined or hyphenated).
        for i in range(args.compounds):
            if i % 3 == 0:
                f.write("".join(rng.choice(thai) for _ in range(rng.randint(2, 3))) + "\n")
            else:
                pair = [rng.choice(english) for _ in range(2)]
                f.write(("-" if rng.random() < 0.3 else "").join(pair) + "\n")

        # 2. Synthetic Thai poems with a shared rhyme ending.
        for _ in range(args.poems):
            key = rng.choice(bucket_keys)
            rhyme_pool = buckets[key]
            r = [rng.choice(rhyme_pool) for _ in range(4)]
            fills = [rng.choice(thai) for _ in range(8)]
            f.write("<|poem|>\n")
            f.write(rng.choice(TH_POEM_TEMPLATES).format(
                a=fills[0], c=fills[1], e=fills[2], g=fills[3],
                d=fills[4], h=fills[5], f=fills[6],
                r1=r[0], r2=r[1], r3=r[2], r4=r[3],
            ) + "\n")

        # 3. Expressive roleplay lines: emotion + emoji + markdown + images.
        emotions = list(TH_EMOTION_LINES)
        for i in range(args.expressive_lines):
            emo = rng.choice(emotions)
            if rng.random() < 0.55:
                line = rng.choice(TH_EMOTION_LINES[emo]).format(name=rng.choice(["อารี", "นัท", "มิก", "เจน"]))
            else:
                line = rng.choice(EN_EMOTION_LINES[emo]).format(name=rng.choice(["Aria", "Mira", "Kai", "Leo"]))
            f.write(line + "\n")

            if i % 7 == 0:
                if rng.random() < 0.5:
                    f.write(f"![{rng.choice(TH_IMAGE_ALTS)}]({rng.choice(['sunn','forest','sea','book','flower'])}.png)\n")
                else:
                    f.write(f"![{rng.choice(EN_IMAGE_ALTS)}]({rng.choice(['garden','city','sea','library'])}.jpg)\n")
            if i % 11 == 0:
                f.write("<|image|> " + rng.choice(TH_IMAGE_ALTS + EN_IMAGE_ALTS) + "\n")
            if i % 13 == 0:
                f.write("<|markdown|> " + rng.choice(MARKDOWN_BITS).format(w=rng.choice(thai[:5000])) + "\n")
            if i % 17 == 0:
                f.write(rng.choice(EMOJIS) + " " + rng.choice(EMOJIS) + "\n")

    size = args.out.stat().st_size / 1_000_000
    print(f"Wrote {args.out} ({size:.2f} MB)")
    print(f"  compounds: {args.compounds} | poems: {args.poems} | expressive lines: {args.expressive_lines}")
    print(f"  rhyme buckets with >=20 words: {len(buckets)}")


if __name__ == "__main__":
    main()
