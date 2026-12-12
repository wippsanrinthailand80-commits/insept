"""Extra coding / output types for Thai+English roleplay.

This does not require a pretrained checkpoint. It gives your AI a stable,
markdown-native format vocabulary it can use in training data and at inference.

Roleplay types:
  dialogue, action, narration, thought, emotion, scene, ooc, whisper, status,
  image, poem, markdown, code, qramola, memory, relationship

Programming / fenced-code types:
  python, javascript, typescript, json, markdown, bash, sql, html, css,
  text, thai, qramola
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from expression import express  # type: ignore

from src.qramola_kv import render_qramola  # type: ignore

ROLEPLAY_TYPES = [
    "dialogue", "action", "narration", "thought", "emotion", "scene",
    "ooc", "whisper", "status", "image", "poem", "markdown", "code",
    "qramola", "memory", "relationship",
]

CODE_LANGUAGES = [
    "python", "javascript", "typescript", "json", "markdown", "bash",
    "sql", "html", "css", "text", "thai", "qramola",
]

EMOTION_TAGS = [
    "joy", "love", "sad", "shy", "playful", "calm", "surprise",
    "curious", "anger", "fear", "proud", "neutral",
]


@dataclass
class Scene:
    time: str = ""
    place: str = ""
    mood: str = ""
    characters: list[str] = field(default_factory=list)
    goal: str = ""


@dataclass
class Status:
    mood: str = "neutral"
    relationship: str = ""
    affection: int | None = None
    trust: int | None = None
    tension: int | None = None
    goal: str = ""
    condition: str = ""


def render_code_block(language: str, code: str) -> str:
    """Fenced markdown code block. `language` should be one of CODE_LANGUAGES
    but arbitrary aliases are passed through safely."""
    lang = (language or "text").strip().replace("\n", " ").replace("```", "")[:32] or "text"
    code = code.rstrip("\n")
    fence = "```" if "```" not in code else "~~~"
    return f"{fence}{lang}\n{code}\n{fence}"


def render_scene(scene: Scene | None = None, **kwargs: Any) -> str:
    scene = scene or Scene(**kwargs)
    chars = ", ".join(scene.characters) if scene.characters else "—"
    lines = [
        "## Scene",
        f"- **Time:** {scene.time or '—'}",
        f"- **Place:** {scene.place or '—'}",
        f"- **Mood:** {scene.mood or '—'}",
        f"- **Characters:** {chars}",
    ]
    if scene.goal:
        lines.append(f"- **Goal:** {scene.goal}")
    return "\n".join(lines)


def _bar(value: int | None, maximum: int = 100) -> str:
    if value is None:
        return "—"
    value = max(0, min(maximum, int(value)))
    filled = round((value / maximum) * 10)
    return "█" * filled + "░" * (10 - filled) + f" {value}%"


def render_status(status: Status | None = None, **kwargs: Any) -> str:
    status = status or Status(**kwargs)
    lines = [
        "**Status**",
        f"- 😊 **Mood:** {status.mood or 'neutral'}",
    ]
    if status.relationship:
        lines.append(f"- 🤝 **Relationship:** {status.relationship}")
    if status.affection is not None:
        lines.append(f"- ❤️ **Affection:** {_bar(status.affection)}")
    if status.trust is not None:
        lines.append(f"- 🔐 **Trust:** {_bar(status.trust)}")
    if status.tension is not None:
        lines.append(f"- ⚡ **Tension:** {_bar(status.tension)}")
    if status.goal:
        lines.append(f"- 🎯 **Goal:** {status.goal}")
    if status.condition:
        lines.append(f"- ⚠️ **Condition:** {status.condition}")
    return "\n".join(lines)


def render_dialogue(speaker: str, content: str, *, emotion: str | None = None,
                    lang: str = "th") -> str:
    body = express(content, emotion or "neutral", lang) if emotion else content
    return f"**{speaker}:** {body}"


def render_action(content: str, speaker: str | None = None) -> str:
    inner = f"{speaker} {content}" if speaker else content
    return f"*{inner.strip()}*"


def render_roleplay(kind: str, content: Any = "", *, speaker: str = "Assistant",
                    emotion: str | None = None, lang: str = "th",
                    metadata: dict[str, Any] | None = None) -> str:
    """Render one roleplay output type.

    `kind` should be in ROLEPLAY_TYPES.
    `metadata` can carry scene/status fields or code `language`.
    """
    kind = kind.strip().lower().replace("-", "_").replace(" ", "_")
    if kind == "dialogue":
        return render_dialogue(speaker, str(content), emotion=emotion, lang=lang)
    if kind == "action":
        return render_action(str(content), speaker=speaker)
    if kind == "narration":
        return f"> {content}"
    if kind == "thought":
        return f"[thought] *{content}*"
    if kind == "emotion":
        return express(str(content), emotion or "neutral", lang)
    if kind == "scene":
        if isinstance(content, Scene):
            return render_scene(content)
        scene_data = dict(metadata or {})
        if isinstance(content, dict):
            scene_data.update(content)
        elif isinstance(content, str) and content:
            scene_data.setdefault("place", content)
        return render_scene(Scene(**scene_data))
    if kind == "ooc":
        return f"(( **OOC:** {content} ))"
    if kind == "whisper":
        return render_action(f"whispers: {content}", speaker=speaker)
    if kind == "status":
        if isinstance(content, Status):
            return render_status(content)
        status_data = dict(metadata or {})
        if isinstance(content, dict):
            status_data.update(content)
        elif isinstance(content, str) and content:
            status_data.setdefault("mood", content)
        return render_status(Status(**status_data))
    if kind == "image":
        alt = (metadata or {}).get("alt", str(content) or "image")
        src = (metadata or {}).get("src", (metadata or {}).get("image", str(content)))
        return f"![{alt}]({src})"
    if kind == "poem":
        return "<|poem|>\n" + str(content)
    if kind == "markdown":
        return str(content)
    if kind == "code":
        return render_code_block((metadata or {}).get("language", "text"), str(content))
    if kind == "qramola":
        if isinstance(content, str):
            return content
        return render_qramola(content)  # type: ignore
    if kind == "memory":
        return f"[memory] {content}"
    if kind == "relationship":
        return render_status(Status(**(metadata or {"relationship": str(content)})))
    raise ValueError(f"Unknown roleplay type {kind!r}; choose from {ROLEPLAY_TYPES}")


def render_transcript(turns: list[dict[str, str]], *, lang: str = "th") -> str:
    """Render simple turns `[{'speaker':..., 'content':..., 'emotion':...}]`."""
    out = []
    for turn in turns:
        out.append(render_dialogue(
            turn.get("speaker", "Assistant"),
            turn.get("content", ""),
            emotion=turn.get("emotion"),
            lang=turn.get("lang", lang),
        ))
    return "\n\n".join(out)


if __name__ == "__main__":
    print(render_dialogue("Aria", "สวัสดีค่ะ ยินดีที่ได้เจอ!", emotion="joy"))
    print()
    print(render_scene(Scene(time="ค่ำคืน", place="ร้านกาแฟ", mood="เขินนิดหน่อย", characters=["Aria", "Mira"])))
    print()
    print(render_status(Status(mood="joy", relationship="close", affection=72, trust=65, goal="เติมพลัง")))
    print()
    print(render_code_block("python", "print('Hello from roleplay')"))
