"""Custom prompt-template loader for `insept` V4.

Anyone can add a template by editing `data/prompts/prompts.json` — no
retraining, no model changes required. Placeholders use `{{var}}` syntax.

Usage:
    from prompts import PromptLibrary
    lib = PromptLibrary()
    system, user = lib.render("translator", text="สวัสดี", lang="English")
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "data" / "prompts" / "prompts.json"


class PromptLibrary:
    def __init__(self, path: str | Path = DEFAULT):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8"))
        self.templates = data.get("templates", {})

    def names(self) -> list[str]:
        return list(self.templates)

    def render(self, name: str, **vars) -> tuple[str, str]:
        """Return (system, user) with `{{var}}` placeholders filled in."""
        if name not in self.templates:
            raise KeyError(f"unknown prompt template {name!r}; have: {self.names()}")
        t = self.templates[name]
        merged = {**t.get("vars", {}), **vars}

        def fill(s: str) -> str:
            for k, v in merged.items():
                s = s.replace("{{" + k + "}}", str(v))
            # leave unmatched placeholders visible so typos are obvious
            return re.sub(r"\{\{(\w+)\}\}", r"[\1]", s)

        return fill(t.get("system", "")), fill(t.get("user", ""))

    def add(self, name: str, system: str, user: str = "", **vars) -> None:
        """Add/override a template and persist it (open for anyone to extend)."""
        self.templates[name] = {"system": system, "user": user, "vars": vars}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        data["templates"] = self.templates
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        print("saved template", name)


if __name__ == "__main__":
    lib = PromptLibrary()
    print("templates:", lib.names())
    print(lib.render("translator", text="สวัส迪", lang="English"))
    print(lib.render("qramola_explain", qramola="k1=1^2(1)|k2=4^3(2)"))