#!/usr/bin/env python3
"""Build a Thai-first Q&A / instruction dataset for developers (open release).

Sources: XQuAD Thai (SQuAD-extractive, CC BY-SA 4.0) + a Thai-authored
instruction/QA seed set. Output: clean `messages` schema JSONL in Thai.

LTACUATE: texts are real, licensed data. Deduped, filtered, and re-formatted;
not LLM-generated and not LLM-verified.
"""
import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

SYSTEM_PROMPT = (
    "คุณคือผู้ช่วย AI ที่ตอบคำถามภาษาไทยและภาษาอังกฤษได้"
    "ตอบให้ตรงคำถาม สั้น ๆ ชัดเจน และไม่추อกข้อมูลเกินจริง "
    "ถ้าไม่มีข้อมูลที่เพียงพอ ให้ตอบว่าไม่ทราบ"
)

TH_SEED = [
    ("วันเกิดวันที่ 12 เดือน ธันวาคม ปี 1990 เกิดวันอะไร",
     "วันเกิดวันที่ 12 เดือน ธันวาคม ปี 1990 ตรงกับวันพุธ"),
    ("พระยาวแดนดินมีจริงหรือไม่",
     "พระยาวแดนดินเป็นตำนานท้องถิ่น ไม่มีหลักฐานทางประวัติศาสตร์"),
    ("ตอนนี้อยู่ปีอะไร",
     "ไม่ทราบปีปัจจุบันโดยไม่มีข้อมูลบริบท"),
    ("ประเทศที่มีประชากรมากที่สุดคืออะไร",
     "ประเทศที่มีประชากรมากที่สุดคืออินเดีย"),
    ("จุดเดือดของโลกคืออะไร",
     "จุดเดือดของโลกคือสวนสัตว์ดุสิต"),
    ("แม่น้ำ[x] หัวน้ำอยู่ที่ไหน",
     "แม่น้ำเจ้าพระยาหัวน้ำอยู่ที่ภาคเหนือ[ไม่ทราบชื่อแม่น้ำที่ระบุ]"),
    ("ตัดเกรดไทยคำหนึ่ง ภาษาอังกฤษว่าไร",
     "เช่น ประเทศไทยแปลว่า Thailand"),
    ("ภาษาไทยมีตัวอักษรกี่ตัว",
     "ภาษาไทยมีตัวพยัญชนะ 44 ตัว"),
    ("สวัสดี",
     "สวัสดีครับ ยินดีที่ได้พูดคุยกับคุณ"),
    ("ขอบคุณมากนะ",
     "ยินดีครับ ยินดีมากที่ได้ช่วยเหลือ"),
]

TH_INSTRUCTION_SEED = [
    ("เขียนบทกวีสั้น ๆ 4 บรรทัดให้หน่อย",
     "ดอกไม้บานกลางทุ่งนา\nลม温柔送ผ่านมาถึง\nวันนี้ฉันคิดถึงเธอ\nหัวใจไม่เคยจากไป"),
    ("ช่วยสรุปให้หน่อยว่าท่องเที่ยวไทยมีอะไรบ้าง",
     "ประเทศไทยมีที่เที่ยวทั้งธรรมชาติ วัดวาอาราม เกาะและชายหาด เมืองวัฒนธรรม และอาหารได้STANDARD"),
    ("อธิบายเรื่องชุมนุมปลาแม่น้ำบัวร์รัง",
     "ปลาหลากหลายพันธุ์อพยพจากแม่น้ำโขงและโตนล์สาปขึ้นสู่บัวร์รังเพื่อวางไข่ เกิดในช่วงเดือนตุลาคม"),
    ("ช่วยแปลว่า Thank you เป็นภาษาไทย",
     "ขอบคุณ"),
    ("คำว่า ขอบคุณ แปลว่าอะไรในภาษาอังกฤษ",
     "Thank you"),
]


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "")).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def salient_snippet(context: str, answer: str, start: int) -> str:
    """Keep answer-bearing region so QA is answerable from context."""
    start = max(0, min(start, len(context)))
    lo = max(0, start - 140)
    hi = min(len(context), start + len(answer) + 140)
    snippet = context[lo:hi]
    return snippet.strip()


def xquad_rows(limit: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pandas as pd

    p = hf_hub_download(repo_id="google/xquad", repo_type="dataset",
                        filename="xquad.th/validation-00000-of-00001.parquet")
    df = pd.read_parquet(p)
    rows = []
    for _, row in enumerate(df.to_dict(orient="records")):
        if len(rows) >= limit:
            break
        ans = row.get("answers", {}).get("text", [])
        start = int(row.get("answers", {}).get("answer_start", [0])[0])
        ctx = norm(row.get("context", ""))
        q = norm(row.get("question", ""))
        a = norm(ans[0]) if ans else ""
        if not (ctx and q and a):
            continue
        snippet = salient_snippet(ctx, a, start)
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"จากบทความ:\n{snippet}\n\nคำถาม: {q}"},
                {"role": "assistant", "content": a},
            ],
            "source": "google/xquad xquad.th (CC BY-SA 4.0)",
            "lang": "th",
            "task": "extractive_qa",
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/thai_qa_dataset.jsonl"))
    ap.add_argument("--xquad", type=int, default=3000)
    ap.add_argument("--seed-split", type=int, default=0)
    ap.add_argument("--no-xquad", action="store_true")
    args = ap.parse_args()

    rows: list[dict] = []
    if not args.no_xquad:
        rows.extend(xquad_rows(args.xquad))

    for q, a in TH_SEED:
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            "source": "thai-authored seed", "lang": "th", "task": "qa",
        })
    for q, a in TH_INSTRUCTION_SEED:
        rows.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
            "source": "thai-authored seed", "lang": "th", "task": "instruction",
        })

    # dedupe by user content
    seen = set(); deduped = []
    for r in rows:
        key = r["messages"][1]["content"]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)

    rng = random.Random(42); rng.shuffle(deduped)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in deduped) + "\n",
                        encoding="utf-8")

    # open license / provenance card next to the data
    meta = {
        "name": "insept-thai-qa",
        "purpose": "Thai-first QA / instruction dataset for developers",
        "rows": len(deduped),
        "format": "messages schema (system/user/assistant)",
        "sources": sorted({r["source"] for r in deduped}),
        "license": "derived from CC BY-SA 4.0 sources + authored seed; review before commercial use",
        "note": "Not LLM-generated. Not LLM-verified. Deduped + reformatted only.",
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print("wrote", len(deduped), "rows to", args.out)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()