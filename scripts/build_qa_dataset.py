#!/usr/bin/env python3
"""Convert real licensed Dolly (EN) + XQuAD Thai (xquad.th) into my Q&A chat JSONL."""
import argparse
import json
import random
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOLLY_URL = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"

SECRET_RE = re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,})\b", re.I)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


def clean_text(s: str) -> str:
    s = (s or "").replace("\ufeff", ""); s = SECRET_RE.sub("[REDACTED_SECRET]", s); s = EMAIL_RE.sub("[REDACTED_EMAIL]", s); return s.strip()


def msg(role, content): return {"role": role, "content": content}


def acceptable(messages) -> bool:
    text = "\n".join(m["content"] for m in messages); 
    if SECRET_RE.search(text): return False
    # Let safety/moderation filtering run separately; don't discard instruction
    # examples merely because they discuss prompt injection.
    return all(m["content"].strip() for m in messages)


def fetch_dolly(path: Path) -> list[dict]:
    if not path.exists():
        with urllib.request.urlopen(DOLLY_URL, timeout=120) as r: path.write_bytes(r.read())
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def fetch_xquad(path: Path) -> list[dict]:
    if path.exists(): return json.loads(path.read_text(encoding="utf-8"))["data"]
    # Current HF XQuAD package. We instead rely on caller-provided converted
    # `xquad_th_messages.jsonl` if simple XQuAD json isn't available.
    raise FileNotFoundError(path)


def convert_dolly(rows, limit=None):
    out = []; rng = random.Random(42); rng.shuffle(rows)
    for i, row in enumerate(rows):
        instruction = clean_text(row.get("instruction", "")); context = clean_text(row.get("context", "")); response = clean_text(row.get("response", ""))
        if not instruction or not response: continue
        user = instruction if not context else instruction + "\n\nContext:\n" + context
        messages = [
            msg("system", "Answer accurately and concisely. If the context does not support an answer, say you can't verify."),
            msg("user", user), msg("assistant", response),
        ]
        if acceptable(messages):
            out.append({"messages": messages, "source": "databricks-dolly-15k", "license": "CC-BY-SA-3.0", "id": row.get("id", f"dolly-{i}"), "lang": "en"})
        if limit and len(out) >= limit: break
    return out


def convert_xquad_parquet(limit=None):
    from huggingface_hub import hf_hub_download
    import pandas as pd

    p = hf_hub_download(repo_id="google/xquad", repo_type="dataset", filename="xquad.th/validation-00000-of-00001.parquet")
    df = pd.read_parquet(p); out = []
    for i, row in enumerate(df.to_dict(orient="records")):
        context = clean_text(row.get("context", "")); question = clean_text(row.get("question", "")); answers = row.get("answers") or {}; texts = answers.get("text") or []
        if not context or not question or len(texts) == 0: continue
        answer = clean_text(str(texts[0])); 
        if not answer: continue
        starts = answers.get("answer_start") or [context.find(answer)]; start = int(starts[0]) if len(starts) else context.find(answer); 
        if start < 0: start = context.find(answer)
        start = max(0, min(start, len(context))); mid = start + len(answer); lo = max(0, start - 250); hi = min(len(context), mid + 250); excerpt = context[lo:hi].strip(); 
        # Keep answer-bearing context; full paragraphs often exceed SEQ=256.
        user = excerpt + "\n\nQuestion: " + question
        messages = [msg("system", "Answer from the provided context. If context lacks evidence, say can't verify."), msg("user", user), msg("assistant", answer)]
        if acceptable(messages):
            out.append({"messages": messages, "source": "google/xquad xquad.th", "license": "CC-BY-SA-4.0", "id": str(row.get("id", i)), "lang": "th"})
        if limit and len(out) >= limit: break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "data" / "conversations_qa.jsonl"); ap.add_argument("--dolly-limit", type=int, default=8000); ap.add_argument("--xquad-limit", type=int, default=800); ap.add_argument("--dolly-cache", type=Path, default=Path("/tmp/opencode/dolly.jsonl")); args = ap.parse_args()
    args.dolly_cache.parent.mkdir(parents=True, exist_ok=True); out = convert_dolly(fetch_dolly(args.dolly_cache), args.dolly_limit); print("Dolly:", len(out))
    try:
        x = convert_xquad_parquet(args.xquad_limit); print("XQuAD TH:", len(x)); out.extend(x)
    except Exception as e: print("XQuAD conversion failed:", e)
    rng = random.Random(42); rng.shuffle(out); args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8"); print("wrote", len(out), "real Q&A conversations to", args.out)

    provenance = args.out.with_name("DATASET_SOURCES.md"); provenance.write_text("""# Real Q&A dataset sources\n\n- `databricks/databricks-dolly-15k` — CC BY-SA 3.0; English instruction/Q&A.\n- `google/xquad` `xquad.th` — CC BY-SA 4.0; real Thai extractive Q&A.\n\nConverted to my `messages` chat format. Basic secret + email redaction + empty filtering. **No claim** for explicit/harmful-content scan, hallucination verification, privacy review, dedup beyond source, or license compatibility. Real data requires source attribution + share-alike review before publishing derivatives.\n\nXQuAD full contexts are excerpted around answer spans to fit short `SEQ=256`.\n""", encoding="utf-8")


if __name__ == "__main__": main()
