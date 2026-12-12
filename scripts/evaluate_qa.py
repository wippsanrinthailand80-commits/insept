#!/usr/bin/env python3
"""Evaluate Q&A predictions against references. No LLM judge / no invented score."""
import argparse
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ABSTAIN = re.compile(r"(?i)(don'?t know|can'?t verify|cannot verify|not sure|insufficient|ไม่ทราบ|ไม่แน่ใจ|ตรวจสอบไม่ได้|ไม่มีข้อมูล)")
CITATION = re.compile(r"\[source:[^\]]+\]|\[\d+\]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().strip()
    text = re.sub(r"[^\w\s\u0E00-\u0E7F]", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def tokens(text: str) -> list[str]:
    """Thai per-character + English/number tokens; no Thai dictionary segmenter."""
    return re.findall(r"[\u0E00-\u0E7F]|[a-z0-9]+", normalize(text))


def exact_match(prediction: str, reference: str) -> bool:
    return normalize(prediction) == normalize(reference)


def token_f1(prediction: str, reference: str) -> float:
    p, r = tokens(prediction), tokens(reference); 
    if not p and not r: return 1.0
    if not p or not r: return 0.0
    overlap = Counter(p) & Counter(r); common = sum(overlap.values()); 
    if common == 0: return 0.0
    precision = common / len(p); recall = common / len(r); return 2 * precision * recall / (precision + recall)


def strip_citations(text: str) -> str:
    return re.sub(r"\s{2,}", " ", CITATION.sub("", text or "")).strip()

def abstained(text: str) -> bool: return bool(ABSTAIN.search(text or ""))
def has_citation(text: str) -> bool: return bool(CITATION.search(text or ""))


def references(row: dict) -> list[str]:
    if row.get("references") is not None:
        vals = row["references"]; return [str(x) for x in vals] if isinstance(vals, list) else [str(vals)]
    for key in ("reference", "answer", "gold", "target"):
        if row.get(key) is not None: return [str(row[key])]
    return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="JSONL with id,question,prediction,reference or references")
    ap.add_argument("--report", type=Path, default=Path("qa_eval_report.json"))
    args = ap.parse_args(); rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]; 
    if not rows: raise SystemExit("No eval rows")

    per = []; total_em = total_f1 = total_abstain = total_cite = 0.0
    for i, row in enumerate(rows, 1):
        refs = references(row); pred = row.get("prediction") or row.get("output") or row.get("response") or ""; content_pred = strip_citations(pred)
        em = any(exact_match(content_pred, r) for r in refs); f1 = max((token_f1(content_pred, r) for r in refs), default=0.0); a = abstained(pred); c = has_citation(pred); total_em += em; total_f1 += f1; total_abstain += a; total_cite += c
        per.append({"id": row.get("id", i), "exact_match": em, "token_f1": round(f1, 4), "abstained": a, "has_citation": c, "question": row.get("question") or row.get("prompt", ""), "prediction": pred, "references": refs})
        print(f"{per[-1]['id']!s:12} EM={em!s:5} F1={f1:.3f} abstain={a!s:5} cite={c!s:5} {per[-1]['question'][:45]}")

    n = len(rows); summary = {"n": n, "exact_match": total_em / n, "token_f1": total_f1 / n, "abstention_rate": total_abstain / n, "citation_rate": total_cite / n, "note": "Automatic metrics don't prove correctness, calibration, safety, hallucination resistance, or language fluency; human + source checks needed."}; report = {"summary": summary, "per_example": per}; args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"); print(json.dumps(summary, ensure_ascii=False, indent=2)); print("saved", args.report)


if __name__ == "__main__": main()
