#!/usr/bin/env python3
"""Merge 4 subagent harvests + slang, then retrain the tokenizer.

Merges into EXPANDED files (originals kept):
  data/thai_vocab_all.txt + found_thai.txt + slang_th(_additions).json forms
      -> data/thai_vocab_all_expanded.txt
  data/english_vocab_30000.txt + found_english.txt + slang_en(_additions).json forms
      -> data/english_vocab_expanded.txt
  slang_th.json + slang_th_additions.json -> slang_th.json (merged, original backed up)
  slang_en.json + slang_en_additions.json -> slang_en.json (merged, original backed up)

Then run the caller to rebuild corpora + retrain.
"""
import json
import random
import re
import shutil
from pathlib import Path

DATA = Path("data")


def load_lines(p: Path) -> list[str]:
    if not p.exists():
        return []
    return [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


THAI_RE = re.compile(r"[\u0E00-\u0E7F]+$")


def clean_thai_token(w: str) -> str:
    s = w.strip()
    s = re.sub(r"^\([^)]*\)\s*", "", s)      # strip leading (note)
    s = re.sub(r"\s*\([^)]*\)$", "", s)      # strip trailing (note)
    s = re.sub(r"^\.\.\.+|\.\.\.+$", "", s).strip()
    return s


def merge_vocab(base: list[str], extra: list[str], slang_forms: list[str]) -> list[str]:
    seen, out = set(), []
    for w in base + extra + slang_forms:
        k = w.strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(w.strip())
    return out


def merge_slang(name: str, additions_name: str) -> int:
    p = DATA / name
    add_p = DATA / additions_name
    if not add_p.exists():
        return len(json.loads(p.read_text(encoding="utf-8"))) if p.exists() else 0
    if p.exists():
        shutil.copy(p, p.with_suffix(".json.bak"))
    current = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    additions = json.loads(add_p.read_text(encoding="utf-8"))
    for canonical, forms in additions.items():
        slot = current.setdefault(canonical, [])
        existing = {(f.get("form"), f.get("note")) for f in slot}
        for form in forms:
            key = (form.get("form"), form.get("note"))
            if key in existing:
                continue
            if form.get("level") not in ("slang", "mature", "safe"):
                form["level"] = "slang"
            slot.append(form)
            existing.add(key)
    p.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(current)


def slang_forms(p: Path) -> list[str]:
    if not p.exists():
        return []
    table = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for canonical, forms in table.items():
        out.append(canonical)
        out.extend(f.get("form", "") for f in forms)
    return [x for x in out if x]


def main() -> None:
    # Filter noise + cap the huge harvested list; keep base + slang intact.
    found_thai = [clean_thai_token(w) for w in load_lines(DATA / "found_thai.txt")]
    found_thai = [w for w in found_thai if w and len(w) <= 30 and THAI_RE.fullmatch(w)]
    uniq_thai = list(set(found_thai))
    if len(uniq_thai) > 60000:
        found_thai = random.Random(0).sample(uniq_thai, 60000)
    else:
        found_thai = uniq_thai
    thai = merge_vocab(
        load_lines(DATA / "thai_vocab_all.txt"),
        found_thai,
        slang_forms(DATA / "slang_th.json"),
    )
    # Cap the huge harvested list so RAM/time don't explode; filter junk.
    found_english = [w for w in load_lines(DATA / "found_english.txt")
                     if len(w) >= 2 and len(w) <= 24 and re.fullmatch(r"[a-z]+", w)]
    if len(found_english) > 60000:
        found_english = random.Random(0).sample(found_english, 60000)
    eng = merge_vocab(
        load_lines(DATA / "english_vocab_30000.txt"),
        found_english,
        slang_forms(DATA / "slang_en.json"),
    )

    thai_slang_n = merge_slang("slang_th.json", "slang_th_additions.json")
    eng_slang_n = merge_slang("slang_en.json", "slang_en_additions.json")

    (DATA / "thai_vocab_all_expanded.txt").write_text("\n".join(thai) + "\n", encoding="utf-8")
    (DATA / "english_vocab_expanded.txt").write_text("\n".join(eng) + "\n", encoding="utf-8")

    print(f"Thai vocab expanded: {len(thai):,} (base {len(load_lines(DATA/'thai_vocab_all.txt')):,})")
    print(f"English vocab expanded: {len(eng):,} (base {len(load_lines(DATA/'english_vocab_30000.txt')):,})")
    print(f"Slang TH canonical keys: {thai_slang_n} | Slang EN canonical keys: {eng_slang_n}")


if __name__ == "__main__":
    main()
