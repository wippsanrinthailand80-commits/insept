#!/usr/bin/env python3
"""Train only a query router between two FROZEN experts; not merge/retrain weights.

Real preferred JSONL:
  {"query":"...", "preferred_expert":"a|b|original|qa"}
or scored outputs:
  {"query":"...", "prediction_a":"...", "prediction_b":"...", "reference":"..."}

Choose preferred_expert per query using human eval / actual outputs scored
against references. No claim router improves outputs if experts are toy.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--data", type=Path, default=ROOT / "data" / "moe_router_preferences.jsonl"); ap.add_argument("--out", type=Path, default=ROOT / "insept_moe_router.pt"); ap.add_argument("--epochs", type=int, default=300); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--demo", action="store_true"); args = ap.parse_args()
    sys_path = str(ROOT); 
    import sys; sys.path.insert(0, sys_path); sys.path.insert(0, str(ROOT / "src"))
    from moe import FEATURE_NAMES, PromptRouter, preferred_expert, query_of, train_router

    if args.demo:
        rows = [{"query": "What is 2+2?", "preferred_expert": "qa"}, {"query": "Answer this real question.", "preferred_expert": "b"}, {"query": "[joy] *smiles* hello", "preferred_expert": "original"}, {"query": "k1=1^2(1)|k2=4^3(2)", "preferred_expert": "a"}] * 20
    else:
        if not args.data.exists(): raise SystemExit(f"Missing {args.data}. Real preference or scored-output JSONL needed; --demo only tests mechanics.")
        rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]; 
    if not rows: raise SystemExit("No router examples")
    # Validate all targets before training.
    targets = [preferred_expert(r) for r in rows]; print("examples", len(rows), "preferred", dict(Counter(targets))); print("features", len(FEATURE_NAMES)); router = PromptRouter(); history = train_router(router, rows, epochs=args.epochs, lr=args.lr); router.save(args.out, experts=["original", "qa"], extra={"source": str(args.data), "history": history, "note": "router only; experts frozen; output quality not proven"}); print("saved router", args.out); 
    for sample in rows[:5]: print("sample", query_of(sample)[:45], router.weights(query_of(sample)))

if __name__ == "__main__": main()
