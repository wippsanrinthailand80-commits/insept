#!/usr/bin/env python3
"""Expand V4 training data from Hugging Face datasets (runs on Colab).

Produces the two streams `scripts/train_v4.py` consumes:

    data/v4/chat.jsonl   -> --data        (assistant-only masked chat rows)
    data/v4/lm.txt       -> --lm-corpus   (plain text / QRaMola-ish lines)
    data/v4/manifest.json -> provenance (repo, config, split, license, counts)

Presets live in `data/v4_sources.json`; add/remove entries without code changes.
Big datasets are streamed and capped, so Colab disk/RAM stay bounded.

Examples
--------
    # inspect schema/labels only
    python3 scripts/prepare_v4_data.py --dry-run

    # actually build (Colab; `pip install datasets` first)
    python3 scripts/prepare_v4_data.py --max-chat-rows 20000 --max-lm-chars 4000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

THAI_RE = re.compile(r"[\u0E00-\u0E7F]")
ALPHA_RE = re.compile(r"[A-Za-z\u0E00-\u0E7F]")

QA_SYSTEM = "คุณคือผู้ช่วย AI ที่ตอบคำถามภาษาไทยและภาษาอังกฤษได้ ตอบให้ตรงคำถาม สั้น ๆ ชัดเจน ถ้าไม่มีข้อมูลให้ตอบว่าไม่ทราบ"


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def iter_rows(spec: dict, *, streaming: bool = True) -> Iterable[dict]:
    if "path" in spec:  # local file (offline tests / pre-downloaded)
        path = Path(spec["path"])
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("pip install datasets (Colab: !pip -q install datasets)") from exc
    ds = load_dataset(
        spec["repo"],
        spec.get("config"),
        split=spec.get("split", "train"),
        streaming=streaming,
    )
    for row in ds:
        yield dict(row)


def convert_row(row: dict, spec: dict) -> list[dict[str, str]] | str | None:
    fmt = spec.get("format", "messages")
    system = spec.get("system", QA_SYSTEM)

    if fmt == "messages":
        messages = row.get("messages")
        if not isinstance(messages, list):
            return None
        return messages

    if fmt == "plain":
        text = row.get(spec.get("text_key", "text"))
        return str(text) if text else None

    if fmt == "squad":
        context = str(row.get(spec.get("context_key", "context")) or "")
        question = str(row.get(spec.get("question_key", "question")) or "")
        answers = row.get(spec.get("answers_key", "answers")) or {}
        texts = answers.get("text") if isinstance(answers, dict) else None
        if not context or not question or not texts:
            return None
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": f"จากบทความ:\n{context}\n\nคำถาม: {question}"},
            {"role": "assistant", "content": str(texts[0])},
        ]

    if fmt in {"instruction", "alpaca", "dolly"}:
        if fmt == "dolly":
            instruction = str(row.get("instruction") or "")
            context = str(row.get("context") or "").strip()
            output = str(row.get("response") or "")
            if context:
                instruction = f"{instruction}\n\n{context}"
        else:
            instruction = str(row.get("instruction") or "")
            extra = str(row.get("input") or "").strip()
            output = str(row.get("output") or "")
            if extra:
                instruction = f"{instruction}\n\n{extra}"
        if not instruction or not output:
            return None
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": output},
        ]

    raise ValueError(f"unknown format: {fmt}")


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
def thai_ratio(text: str) -> float:
    alpha = ALPHA_RE.findall(text or "")
    if not alpha:
        return 0.0
    return len(THAI_RE.findall(text)) / len(alpha)


def digest(text: str) -> str:
    return hashlib.blake2b(text.strip().encode("utf-8"), digest_size=12).hexdigest()


def valid_chat(messages: list[dict], *, min_chars: int, thai_only: bool) -> bool:
    if not messages or messages[-1].get("role") != "assistant":
        return False
    if not any(m.get("role") == "assistant" for m in messages):
        return False
    joined = " ".join(str(m.get("content", "")) for m in messages)
    if len(joined) < min_chars:
        return False
    if thai_only and thai_ratio(joined) < 0.15:
        return False
    return True


def valid_text(text: str, *, min_chars: int, thai_only: bool, min_thai_ratio: float) -> bool:
    if len(text) < min_chars:
        return False
    if thai_only and thai_ratio(text) < min_thai_ratio:
        return False
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--presets", type=Path, default=ROOT / "data" / "v4_sources.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "v4")
    ap.add_argument("--max-chat-rows", type=int, default=20_000)
    ap.add_argument("--max-lm-chars", type=int, default=4_000_000)
    ap.add_argument("--min-chat-chars", type=int, default=20)
    ap.add_argument("--min-lm-chars", type=int, default=200)
    ap.add_argument("--min-thai-ratio", type=float, default=0.2)
    ap.add_argument("--no-thai-filter", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="print schema + first converted rows; write nothing")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.presets.exists():
        raise SystemExit(f"missing presets: {args.presets}")
    presets = json.loads(args.presets.read_text(encoding="utf-8"))

    seen: set[str] = set()
    manifest: dict[str, Any] = {"presets": str(args.presets), "chat": [], "lm": [], "counts": {}}
    chat_rows: list[str] = []
    lm_parts: list[str] = []
    lm_chars = 0

    for spec in presets.get("chat", []):
        name = spec.get("name") or spec.get("repo") or spec.get("path")
        used = skipped = 0
        samples: list[str] = []
        for row in iter_rows(spec):
            converted = convert_row(row, spec)
            if not isinstance(converted, list) or not valid_chat(
                converted,
                min_chars=args.min_chat_chars,
                thai_only=spec.get("thai_only", not args.no_thai_filter),
            ):
                skipped += 1
                continue
            key = digest("".join(str(m["content"]) for m in converted))
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            if args.dry_run and len(samples) < 2:
                samples.append(json.dumps(converted, ensure_ascii=False)[:400])
            if not args.dry_run:
                chat_rows.append(json.dumps({"messages": converted, "meta": {"source": name, "license": spec.get("license", "unknown")}}, ensure_ascii=False))
            used += 1
            if used >= args.max_chat_rows:
                break
        manifest["chat"].append({"name": name, "repo": spec.get("repo"), "config": spec.get("config"),
                                 "split": spec.get("split"), "license": spec.get("license", "unknown"),
                                 "used": used, "skipped": skipped})
        print(f"[chat] {name}: used={used} skipped={skipped}")
        if args.dry_run:
            for s in samples:
                print("   sample:", s)

    if not args.dry_run:
        for spec in presets.get("lm", []):
            name = spec.get("name") or spec.get("repo") or spec.get("path")
            used = skipped = 0
            for row in iter_rows(spec):
                text = convert_row(row, spec)
                if not isinstance(text, str) or not valid_text(
                    text,
                    min_chars=args.min_lm_chars,
                    thai_only=spec.get("thai_only", not args.no_thai_filter),
                    min_thai_ratio=spec.get("min_thai_ratio", args.min_thai_ratio),
                ):
                    skipped += 1
                    continue
                key = digest(text)
                if key in seen:
                    skipped += 1
                    continue
                seen.add(key)
                lm_parts.append(text.replace("\n", " ").strip())
                used += 1
                lm_chars += len(text)
                if lm_chars >= args.max_lm_chars:
                    break
            manifest["lm"].append({"name": name, "repo": spec.get("repo"), "config": spec.get("config"),
                                   "split": spec.get("split"), "license": spec.get("license", "unknown"),
                                   "docs": used, "skipped": skipped})
            print(f"[lm]   {name}: docs={used} skipped={skipped} chars={lm_chars:,}")
            if lm_chars >= args.max_lm_chars:
                break

    manifest["counts"] = {"chat_rows": len(chat_rows), "lm_chars": lm_chars}
    print(json.dumps(manifest["counts"], indent=2))

    if args.dry_run:
        print("[dry-run] nothing written")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "chat.jsonl").write_text("\n".join(chat_rows) + ("\n" if chat_rows else ""), encoding="utf-8")
    (args.out_dir / "lm.txt").write_text("\n".join(lm_parts) + ("\n" if lm_parts else ""), encoding="utf-8")
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", args.out_dir / "chat.jsonl", args.out_dir / "lm.txt", args.out_dir / "manifest.json")


if __name__ == "__main__":
    main()
