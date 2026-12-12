#!/usr/bin/env python3
"""Measure what QRaMola actually achieves in tokens + KV cache.

No claims are made about decoded-language savings unless raw originals are
provided. These tests compare QRaMola against alternative serializations.
"""
import json
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))

# Current scratch model KV per token. FP16 on T4; FP32 if used.
LAYERS = 12
HEADS = 12
HEAD_DIM = 64
KV_PER_TOKEN_FP16 = LAYERS * HEADS * HEAD_DIM * 2 * 2
KV_PER_TOKEN_FP32 = LAYERS * HEADS * HEAD_DIM * 2 * 4


def n(text: str, special: bool = False) -> int:
    return len(tok.encode(text, add_special_tokens=special).ids)


def show_compare(name: str, variants: dict[str, str]) -> None:
    print(f"\n=== {name} ===")
    counts = {k: n(v) for k, v in variants.items()}
    chars = {k: len(v) for k, v in variants.items()}
    baseline = counts.get("QRaMola") or next(iter(counts.values()))
    for k, count in counts.items():
        qramola_savings = (1 - baseline / count) * 100 if count else 0
        print(f"{k:18} tokens={count:4d} chars={chars[k]:4d} chars/token={chars[k]/max(count,1):4.2f} "
              f"QRaMola_save_vs_X={qramola_savings:+5.1f}%")
    print("QRaMola KV FP16 bytes:", baseline * KV_PER_TOKEN_FP16)
    print("QRaMola KV FP32 bytes:", baseline * KV_PER_TOKEN_FP32)


def main() -> None:
    samples = [
        ("user sample k1-k3", "k1=1^2(1)|k2=4^3(2)|k3=9^1()"),
        ("appended sample", "k1=2^1(2)|k2=5^3()|k3=8^2(4)"),
        ("partner context", "k1=1^1(1)|k2=4^3(2)|k3=9^1()"),
    ]
    for name, line in samples:
        kvs = [part.split("=", 1)[0] + "=" + part.split("=", 1)[1] for part in line.split("|")]
        json_compact = json.dumps(dict(line_pairs := [p.split("=", 1) for p in line.split("|")]), ensure_ascii=False)
        # dict(line_pairs) alias above keeps this section simple; print valid JSON:
        json_compact = json.dumps({p.split("=", 1)[0]: p.split("=", 1)[1] for p in line.split("|")}, ensure_ascii=False)
        json_pretty = json.dumps({p.split("=", 1)[0]: p.split("=", 1)[1] for p in line.split("|")}, ensure_ascii=False, indent=2)
        show_compare(name, {
            "QRaMola": line,
            "QRaMola_spaced": " | ".join(line.split("|")),
            "key_value_space": line.replace("|", " "),
            "JSON_compact": json_compact,
            "JSON_pretty": json_pretty,
        })

    print("\n=== Scaling: generated QRaMola contexts ===")
    print(f"KV per token FP16={KV_PER_TOKEN_FP16} bytes | FP32={KV_PER_TOKEN_FP32} bytes")
    print(f"{'pairs':>5} {'tokens':>7} {'tokens/pair':>11} {'chars/token':>11} {'KV_FP16_MB':>10}")
    for pairs in [1, 3, 10, 50, 100, 500, 1000]:
        line = "|".join(f"k{i}={i % 10}^{(i % 4) + 1}({i % 27})" for i in range(1, pairs + 1))
        tokens = n(line); chars = len(line)
        print(f"{pairs:5d} {tokens:7d} {tokens/pairs:11.2f} {chars/max(tokens,1):11.2f} "
              f"{tokens * KV_PER_TOKEN_FP16 / 1_000_000:10.3f}")

    print("\n=== Real available corpus token counts (no paired QRaMola originals) ===")
    probes = [
        "สวัสดีครับ วันนี้เป็นอย่างไรบ้าง",
        "Hello! How are you today?",
        "[joy] *ยิ้ม* สวัสดี 😊",
        "k1=1^2(1)|k2=4^3(2)|k3=9^1()",
    ]
    for p in probes:
        print(f"tokens={n(p):3d} chars={len(p):3d}  {p[:45]}")


if __name__ == "__main__":
    main()
