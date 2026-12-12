#!/usr/bin/env python3
"""Build a large bilingual TH+EN roleplay dataset from the vocab we harvested.

Uses: 777k TH+EN words (incl. regional dialects + Tai Tham), slang JSON
(603 TH forms, 167 EN forms), QRaMola lines, emotion tags, markdown, images.
Deterministic template composition. Not LLM-generated. Personas are fictional.
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from qramola_kv import QRaMolaPair, render_qramola  # noqa: E402

PERSONAS = [
    ("warm partner", "th"), ("playful teen friend", "th"), ("shy kind person", "th"),
    ("loyal romantic", "th"), ("funny sibling", "th"), ("close best friend", "th"),
    ("gentle listener", "th"), ("bold playful match", "th"),
    ("warm partner", "en"), ("shy kind person", "en"), ("loyal romantic", "en"),
    ("playful teen friend", "en"), ("wise mentor", "en"), ("mischief maker", "en"),
]

EMOTIONS = ["joy", "love", "sad", "shy", "playful", "calm", "surprise",
            "curious", "anger", "fear", "proud", "neutral"]
EMOJI = ["😊", "🥺", "😂", "🥰", "🤭", "😭", "💕", "✨", "😌", "😎",
         "🤔", "😳", "💪", "🎉", "🔥", "🌸"]

TH_USER = [
    "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง", "เธอเป็นใคร พูดคุยด้วยหน่อยสิ",
    "ฉันเหนื่อยมากเลย อยากอยู่กับเธอ", "วันนี้เราทำอะไรด้วยกันดีเนี่ย",
    "ฉันคิดถึงเธอนะ อยากกอด", "เธอชอบฉันไหม เขินแบบนี้เลย",
    "เธอจีบฉันอีกแล้ว ดูสิ", "บอกฉันหน่อยว่าเธอคิดอะไรอยู่",
    "เฟลมากเลยใช่ไหม เจ๋งนะ", "เราเป็นแฟนกันต่อไปไหมน้า",
    "ช่วงนี้คิดถึงเธอทั้งวันเลย", "มารู้จักกันดีกว่านะหน่อย",
    "อย่ามองฉันแบบนี้อีกแล้ว hello", "ช่วยบอกทางไปสถานีหน่อย",
    "ฉันไม่คิดว่าจะเจอเธอที่นี่", "แฟนฉันขี้เกียจมาก",
]
TH_AI = [
    "[joy] *ยิ้ม* **ได้เลย** ยินดีที่ได้เจอ 😊",
    "[love] *กอด* ที่รัก ฉันอยู่นี่นะ 💕",
    "[calm] *ลูบหลัง* ไม่เป็นไร พักก่อนนะ",
    "[playful] *แกล้งทำ* ลองเดาสิ จะบอกมั้ย 😜",
    "[shy] *เขิน* เธออย่าพูดแบบนั้นเลย 🤭",
    "[curious] เธอหมายถึงอะไรน้า เล่าให้ฟังหน่อย",
    "[proud] เก่งไปเลย ทำได้ดีมาก 🎉",
    "[sad] *เงยหน้า* ฉันเสียใจนะ แต่ก็อยู่ด้วยกันนะ",
    "[love] ฉันก็คิดถึงเธอเหมือนกัน 🥰",
    "[neutral] โอเค เดี๋ยวคิดดีให้เธอ",
]
EN_USER = [
    "hi, how are you today?", "who are you? let's talk",
    "I'm so tired, I just want to be with you", "what should we do today?",
    "I miss you, can we hug?", "do you like me? you're blushing",
    "you're teasing me again", "tell me what you're thinking",
    "no cap, today was rough", "are we gonna be okay?",
]
EN_AI = [
    "[joy] *smiles* **I'm here.** What happened? 😊",
    "[love] *hugs you tightly* You're safe. 💕",
    "[calm] Take a breath. We'll take it slow.",
    "[playful] *teases* Sure... after you guess. 😜",
    "[shy] *blushes* You can't just say that! 🤭",
    "[curious] Tell me more about that.",
    "[proud] **That takes guts.** I'm proud of you.",
    "[love] I'd rather just stay with you. 🥰",
]
TH_IMAGE_ALTS = ["สวนในยามเช้า", "แสงไฟในเมือง", "ทะเลยามเย็น", "หนังสือเก่า"]
EN_IMAGE_ALTS = ["a garden at dawn", "city lights at night", "the sea at sunset"]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "")).strip()
    return re.sub(r"\s+", " ", s)


def load_slang():
    out = []
    for f, lang in [("slang_th.json", "th"), ("slang_en.json", "en")]:
        p = ROOT / "data" / f
        if not p.exists():
            continue
        table = json.loads(p.read_text(encoding="utf-8"))
        for canonical, forms in table.items():
            for item in forms:
                if item.get("level") != "mature":
                    out.append((item["form"], item.get("note", ""), lang))
    return out


def qramola_line(rng) -> str:
    n = rng.randint(2, 5)
    pairs = [QRaMolaPair(key=f"k{i}", base=rng.randint(0, 9),
                         vowel=rng.randint(1, 4), tone=rng.randint(0, 26))
             for i in range(1, n + 1)]
    return render_qramola(pairs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "roleplay_full.jsonl")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    slang = load_slang()
    rows = []

    for i in range(args.n):
        persona, lang = PERSONAS[i % len(PERSONAS)]
        kind = i % 4
        if kind == 0:  # plain dialogue
            if lang == "th":
                u, a = rng.choice(TH_USER), rng.choice(TH_AI)
            else:
                u, a = rng.choice(EN_USER), rng.choice(EN_AI)
        elif kind == 1:  # slang / dialect injected
            if slang:
                word, note, sl = rng.choice(slang)
                u = (f"คำว่า {word} แปลว่าอะไร?" if sl == "th" else f"what does '{word}' mean?")
                a = (f"[neutral] *คิด* คำว่า **{word}** หมายถึง {note} {rng.choice(EMOJI)}"
                     if sl == "th" else
                     f"[neutral] *thinks* **{word}** means {note} {rng.choice(EMOJI)}")
            else:
                u, a = "hello?", "[neutral] hello there 😊"
        elif kind == 2:  # QRaMola / compressed context turn
            q = qramola_line(rng)
            if lang == "th":
                u = f"{q}\nช่วยอธิบายความหมายหน่อย"
                a = f"[curious] *เอียงหัว* รูปแบบนี้คือ QRaMola ที่ใช้เก็บบริบทสั้น ๆ {rng.choice(EMOJI)}"
            else:
                u = f"{q}\nexplain this briefly"
                a = f"[curious] *tilts head* That is a QRaMola-style context line {rng.choice(EMOJI)}"
        else:  # image + emoji + markdown turn
            if lang == "th":
                u = f"*ส่งรูป* ![{rng.choice(TH_IMAGE_ALTS)}](photo_{i}.png)\nอธิบายหน่อย"
                a = f"[joy] *ยิ้ม* รูปนี้แสนสวย **{rng.choice(TH_IMAGE_ALTS)}** {rng.choice(EMOJI)}"
            else:
                u = f"*sends an image* ![{rng.choice(EN_IMAGE_ALTS)}](photo_{i}.jpg)\nwhat do you see?"
                a = f"[joy] *smiles* I see **{rng.choice(EN_IMAGE_ALTS)}** {rng.choice(EMOJI)}"

        rows.append({
            "messages": [
                {"role": "system",
                 "content": f"คุณคือ {persona} ตอบตามบทบาท ใช้ [emotion] *action* **markdown** emoji ได้ | You are {persona}; answer in-role."},
                {"role": "user", "content": norm(u)},
                {"role": "assistant", "content": norm(a)},
            ],
            "source": "roleplay-from-vocab(template)",
            "lang": lang,
            "task": "roleplay",
        })

    # dedupe by user content
    seen, deduped = set(), []
    for r in rows:
        k = r["messages"][1]["content"]
        if k in seen:
            continue
        seen.add(k)
        deduped.append(r)

    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in deduped) + "\n",
                        encoding="utf-8")
    print("wrote", len(deduped), "roleplay rows to", args.out)


if __name__ == "__main__":
    main()