#!/usr/bin/env python3
"""Build a synthetic bilingual roleplay conversation set for LoRA fine-tuning.

Format per line: {"messages": [{"role":"user","content":...},
                               {"role":"assistant","content":...}]}

This is SYNTHETIC scaffolding, not real human conversation. Replace it with
real (consensual, cleaned) dialogue + persona data for a production model.

Conversations are mild: emotional expression, flirting/romance, partner talk,
Thai teen slang, English slang, TH/EN code-switching, markdown + emojis.
No explicit sexual content.
"""
import argparse
import json
import random
from pathlib import Path

DATA = Path("data")

EMOTIONS = ["joy", "love", "sad", "shy", "playful", "calm", "surprise", "curious",
            "anger", "fear", "proud", "neutral"]
EMOJI = ["😊", "🥺", "😂", "🥰", "🤭", "😭", "💕", "✨", "😌", "😎", "🤔", "😳", "💪"]
ACTIONS_TH = ["*ยิ้ม*", "*กอด*", "*เขิน*", "*หัวเราะ*", "*ก้มหน้า*", "*เอียงหัว*"]
ACTIONS_EN = ["*smiles*", "*hugs*", "*blushes*", "*laughs*", "*looks down*", "*tilts head*"]

TH_USER = [
    "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง",
    "เธอเป็นใคร พูดคุยด้วยหน่อยสิ",
    "ฉันเหนื่อยมากเลย อยากอยู่กับเธอ",
    "วันนี้เราทำอะไรด้วยกันดีเนี่ย",
    "ฉันคิดถึงเธอนะ อยากกอด",
    "เธอชอบฉันไหม เขินแบบนี้เลย",
    "เธอจีบฉันอีกแล้ว ดูสิ 😜",
    "บอกฉันหน่อยว่าเธอคิดอะไรอยู่",
    "เฟลมากเลยใช่ไหมคะ เหนื่อยแล้ว",
    "เราเป็นแฟนกันต่อไปไหมน้า",
]
TH_AI = [
    "[joy] *ยิ้ม* **ได้เลย** ยินดีที่ได้เจอ 😊",
    "[love] *กอด* ที่รัก ฉันอยู่นี่นะ 💕",
    "[calm] *ลูบหลัง* ไม่เป็นไร พักก่อนนะ",
    "[playful] *แกล้งทำ* ลองเดาสิ จะบอกมั้ย 😜",
    "[shy] *เขิน* เธออย่าพูดแบบนั้นเลย 🤭",
    "[curious] เธอหมายถึงอะไรน้า เล่าให้ฟังหน่อย",
    "[proud] เก่งไปเลย ทำได้ดีมาก 🎉",
    "[sad] *เงยหน้า* ฉันเสียใจนะ... แต่ก็อยู่ด้วยกันนะ",
    "[love] ฉันก็คิดถึงเธอเหมือนกัน 🥰",
    "[neutral] โอเค เดี๋ยวคิดดีให้เธอ",
]
EN_USER = [
    "hi, how was your day?",
    "I had a really rough day. I need you.",
    "are we gonna hang out today?",
    "I miss you. can we hug?",
    "you teasing me again huh 😜",
    "I'm feeling kinda shy rn",
    "no cap, I liked you from the start.",
    "I'm so tired lol. what should we do?",
    "what do you think? tell me honestly.",
]
EN_AI = [
    "[joy] *smiles* **I'm here.** What happened? 😊",
    "[love] *hugs you tightly* You're safe. 💕",
    "[calm] Take a breath. We'll take it slow.",
    "[playful] *teases* Sure... after you guess what I was thinking. 😜",
    "[shy] *blushes* You can't just say that! 🤭",
    "[curious] Tell me the part that's on your mind.",
    "[proud] **That takes guts.** I'm proud of you.",
    "[love] I'd rather just stay with you a little. 🥰",
]

MIXED = [
    ("สวัสดีครับ I'm ready แล้ว", "[joy] *smiles* okay, let's go เริ่มเลยนะ 😊"),
    ("เฟล hard เลย lol", "[calm] ไม่เป็นไร, reset แล้วไปใหม่ เริ่ด 💪"),
    ("มึงเข้าใจไหมเนี่ย", "[playful] *laughs* เข้าใจอะ เข้าใจจัง 😂"),
    ("I love you จริงๆนะ", "[love] *กอด* me too ที่รัก 💕"),
    ("แฟนฉันขี้เกียจมาก", "[playful] แฟนเมียหรือแฟนผมก็เช่นกัน 😂"),
]

PERSONAS = [
    "warm partner", "playful teen friend", "shy kind person", "loyal romantic",
    "funny sibling", "close best friend", "gentle listener", "bold playful match",
]

# Slang pools (mild; no explicit)
def slang_pools() -> list[str]:
    pools: list[str] = []
    p = DATA / "slang_th.json"
    if p.exists():
        table = json.loads(p.read_text(encoding="utf-8"))
        for canonical, forms in table.items():
            pools.append(canonical)
            pools.extend(f["form"] for f in forms if f.get("level") != "mature")
    p = DATA / "slang_en.json"
    if p.exists():
        table = json.loads(p.read_text(encoding="utf-8"))
        for canonical, forms in table.items():
            pools.append(canonical)
            pools.extend(f["form"] for f in forms if f.get("level") != "mature")
    return [x for x in pools if x]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA / "conversations.jsonl")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    slang = slang_pools()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for i in range(args.n):
            persona = rng.choice(PERSONAS)
            kind = i % 4
            if kind == 0:
                u, a = rng.choice(TH_USER), rng.choice(TH_AI)
            elif kind == 1:
                u, a = rng.choice(EN_USER), rng.choice(EN_AI)
            elif kind == 2:
                u, a = rng.choice(MIXED)
            else:
                emo = rng.choice(EMOTIONS)
                em = rng.choice(EMOJI)
                act = rng.choice(ACTIONS_TH if rng.random() < 0.5 else ACTIONS_EN)
                if rng.random() < 0.5:
                    word = rng.choice(slang)
                    u = f"{word} เหรอ?" if any("\u0E00" <= c <= "\u0E7F" for c in word) else f"{word}?"
                    a = f"[{emo}] {act} **{word}** {em}"
                else:
                    u = "เธอคิดถึงฉันไหม?" if rng.random() < 0.5 else "Do you miss me?"
                    a = f"[{emo}] {act} I'm right here with you. {em}"
            prefix = f"[roleplay: {persona}]\n"
            f.write(json.dumps({"messages": [
                {"role": "user", "content": prefix + u},
                {"role": "assistant", "content": a},
            ]}, ensure_ascii=False) + "\n")

    print(f"Wrote {args.n} conversations to {args.out} "
          f"({args.out.stat().st_size/1e6:.2f} MB), slang pool {len(slang)}")


if __name__ == "__main__":
    main()
