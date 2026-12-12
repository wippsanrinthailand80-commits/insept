#!/usr/bin/env python3
"""Open, editable emotional-expression layer for roleplay text.

This is the "partially coded" part: instead of relying on the model to invent
emotion, you (or a downstream app) can attach an emotion label and this module
renders it as markdown + action + emoji (+ optional image). The same tags are
used in the enriched training corpus, so the format is consistent.

Usage:
    from expression import express, parse
    out = express("สวัสดี!", emotion="joy", lang="th", image="garden.png", alt="สวน")
    # -> "*ยิ้มกว้าง* สวัสดี! 😊\n\n![สวน](garden.png)"
"""
import argparse
import re
from emoji_set import EMOJIS

# Open-editable emotion map. Add/editing an entry changes both rendering and
# the tags available to your data pipeline -- no model retraining required.
EMOTIONS = {
    "joy": {"emoji": "😊", "th": "*ยิ้มกว้าง*", "en": "*smiles brightly*"},
    "love": {"emoji": "💕", "th": "*กอดแน่น*", "en": "*hugs you tightly*"},
    "sad": {"emoji": "🥺", "th": "*ก้มหน้า*", "en": "*looks down*"},
    "shy": {"emoji": "🤭", "th": "*เขิน*", "en": "*blushes*"},
    "playful": {"emoji": "😜", "th": "*แกล้งทำ*", "en": "*teases*"},
    "calm": {"emoji": "😌", "th": "*หายใจลึก*", "en": "*breathes in*"},
    "surprise": {"emoji": "😳", "th": "*ตาโต*", "en": "*eyes widen*"},
    "curious": {"emoji": "🤔", "th": "*เอียงหัว*", "en": "*tilts head*"},
    "anger": {"emoji": "😤", "th": "*ขมวดคิ้ว*", "en": "*frowns*"},
    "fear": {"emoji": "😰", "th": "*ตัวสั่น*", "en": "*shivers*"},
    "proud": {"emoji": "🎉", "th": "*ยิ้มภูมิใจ*", "en": "*smiles proudly*"},
    "neutral": {"emoji": "", "th": "", "en": ""},
}


def express(text: str, emotion: str = "neutral", lang: str = "th", *,
            emoji: bool = True, action: bool = True, markdown: bool = False,
            image: str | None = None, alt: str | None = None) -> str:
    """Render an emotion-labelled reply as user-facing markdown text."""
    cfg = EMOTIONS.get(emotion, EMOTIONS["neutral"])
    parts: list[str] = []
    if action and cfg[lang]:
        parts.append(cfg[lang])
    parts.append(f"**{text}**" if markdown else text)
    if emoji and cfg["emoji"]:
        parts.append(cfg["emoji"])
    out = " ".join(p for p in parts if p)
    if image:
        out += f"\n\n![{alt or image}]({image})"
    return out


def training_format(text: str, emotion: str, *, lang: str = "th",
                    image: str | None = None, alt: str | None = None) -> str:
    """Same content but with an explicit [emotion] tag for dataset files."""
    return f"[{emotion}] " + express(text, emotion, lang, image=image, alt=alt)


def parse(text: str) -> dict:
    """Extract structured signals from a formatted roleplay line."""
    m = re.search(r"\[emotion:([a-z]+)\]|\[([a-z]+)\]", text)
    emotion = (m.group(1) or m.group(2)) if m else None
    return {
        "emotion": emotion,
        "images": re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", text),
        "actions": re.findall(r"\*([^*\n]+)\*", text),
        "bold": re.findall(r"\*\*([^*\n]+)\*\*", text),
        "emojis": [c for c in text if c in EMOJIS],
        "clean": re.sub(r"\[(?:emotion:)?[a-z]+\]\s*", "", text),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="print examples")
    args = ap.parse_args()
    if args.demo:
        for emo in ["joy", "love", "shy", "sad", "curious"]:
            print("TH:", training_format("สวัสดี วันนี้เป็นอย่างไรบ้าง", emo, lang="th",
                                         image="garden.png", alt="สวนในยามเช้า"))
            print("EN:", training_format("Hello, how are you today?", emo, lang="en"))
            print("PARSED:", parse(training_format("สวัสดี", emo, lang="th")))
            print()


if __name__ == "__main__":
    main()
