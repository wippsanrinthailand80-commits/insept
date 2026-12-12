#!/usr/bin/env python3
"""Benchmark QRaMola vs raw token counts + KV cache on REAL paired examples.

Input JSONL, one per line:
    {"raw": "original text", "qramola": "k1=1^2(1)|k2=4^3(2)", "map": "optional map name"}

Validates QRaMola structure. Reports token + KV savings. With --speed it can
compare generation speed on my checkpoint-compatible scratch model for shorter
contexts. No claims are made unless real paired data is supplied.
"""
import argparse
import json
import time
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
KV_PER_TOKEN_FP16 = 12 * 12 * 64 * 2 * 2
KV_PER_TOKEN_FP32 = 12 * 12 * 64 * 2 * 4

# Reuse QRaMola validator when running from repo root.
try:
    from src.qramola_kv import parse_qramola_line
except Exception:
    def parse_qramola_line(line, *, tone_max=99):
        parts = line.strip().split("|")
        assert parts and all("=" in p for p in parts)
        return parts


def token_count(tok: Tokenizer, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def speed_compare(tok: Tokenizer, raw: str, qramola: str, n: int = 30) -> tuple[float, float]:
    """Same KV generate call; measures prefill+N generated tokens for raw vs QRaMola."""
    import torch

    from src.scratch_kv_cache import load_kv_model

    model, _ = load_kv_model(str(ROOT / "scratch_large_model_salvaged.pt"), device="cpu")
    device = "cpu"

    def run(text: str) -> float:
        ids = tok.encode(text, add_special_tokens=False).ids[: model.seq - n - 1] or [0]
        prompt = torch.tensor([ids], device=device)
        t0 = time.time()
        with torch.no_grad():
            logits, caches = model.prefill(prompt); nxt = int(logits[0, -1].argmax()); pos = len(ids)
            for _ in range(n - 1):
                logits, caches = model.step(torch.tensor([[nxt]], device=device), caches, pos); pos += 1
                nxt = int(logits[0, -1].argmax())
        return time.time() - t0

    return run(raw), run(qramola)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/qramola_pairs.jsonl"))
    ap.add_argument("--tokenizer", type=Path, default=Path("tokenizer/tokenizer.json"))
    ap.add_argument("--speed", action="store_true", help="also run N-token KV speed comparison per pair on CPU checkpoint-compatible model")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"Missing {args.data}. Provide JSONL rows: "
            '{"raw": "original", "qramola": "k1=1^2(1)|k2=..."}'
        )

    tok = Tokenizer.from_file(str(args.tokenizer if args.tokenizer.is_absolute() else ROOT / args.tokenizer))
    rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        raise SystemExit("No paired examples found.")

    print(f"pairs={len(rows)} tokenizer={args.tokenizer}")
    print(f"KV per token FP16={KV_PER_TOKEN_FP16} bytes | FP32={KV_PER_TOKEN_FP32} bytes\n")

    agg = {"raw": 0, "qramola": 0}
    print(f"{'#':>3} {'raw_tok':>8} {'qramola':>8} {'save%':>7} {'KV_save_MB_fp16':>15}")
    for i, row in enumerate(rows, 1):
        raw = row.get("raw") or row.get("raw_text") or row.get("original") or ""
        qramola = row.get("qramola") or row.get("qramola_line") or row.get("encoded") or ""
        if not raw or not qramola:
            print(f"{i:3d} SKIP missing raw/qramola keys"); continue
        parse_qramola_line(qramola, tone_max=26)

        a = token_count(tok, raw); b = token_count(tok, qramola)
        agg["raw"] += a; agg["qramola"] += b
        save = (1 - b / a) * 100 if a else 0
        kv_save_mb = max(0, a - b) * KV_PER_TOKEN_FP16 / 1_000_000
        print(f"{i:3d} {a:8d} {b:8d} {save:+6.1f}% {kv_save_mb:15.3f}")

    if agg["raw"]:
        total_save = (1 - agg["qramola"] / agg["raw"]) * 100
        kv_raw = agg["raw"] * KV_PER_TOKEN_FP16
        kv_q = agg["qramola"] * KV_PER_TOKEN_FP16
        print("\n=== Totals ===")
        print(f"raw tokens={agg['raw']:,} QRaMola tokens={agg['qramola']:,} savings={total_save:+.1f}%")
        print(f"KV FP16 raw={kv_raw/1e6:.3f} MB QRaMola={kv_q/1e6:.3f} MB saved={(kv_raw-kv_q)/1e6:.3f} MB")
        print(f"KV FP32 raw={agg['raw']*KV_PER_TOKEN_FP32/1e6:.3f} MB QRaMola={agg['qramola']*KV_PER_TOKEN_FP32/1e6:.3f} MB")

    if args.speed:
        print("\n=== Speed (CPU, checkpoint-compatible scratch model, N generated) ===")
        for i, row in enumerate(rows, 1):
            raw = row.get("raw") or row.get("raw_text") or row.get("original") or ""
            qramola = row.get("qramola") or row.get("qramola_line") or row.get("encoded") or ""
            if not raw or not qramola:
                continue
            r, q = speed_compare(tok, raw, qramola, args.n)
            print(f"{i:3d} raw={r:.3f}s QRaMola={q:.3f}s speedup={r/max(q,1e-9):.2f}x")


if __name__ == "__main__":
    main()
