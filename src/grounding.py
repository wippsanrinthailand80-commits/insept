"""Citation integrity only. Does NOT verify factual truth/entailment."""
from __future__ import annotations

import re

SOURCE_CITATION = re.compile(r"\[source:([^\]]+)\]")


def cited_ids(answer: str) -> list[str]:
    return SOURCE_CITATION.findall(answer or "")


def unknown_citations(answer: str, available_source_ids: set[str]) -> list[str]:
    return [x for x in cited_ids(answer) if x not in available_source_ids]


def check_citations(answer: str, available_source_ids: set[str]) -> dict:
    cited = cited_ids(answer); unknown = unknown_citations(answer, available_source_ids); known = [x for x in cited if x in available_source_ids]
    return {
        "cited_ids": cited,
        "known_citations": known,
        "unknown_citations": unknown,
        "citation_ids_valid": not unknown,
        "note": "ID validity doesn't prove factual correctness or that source supports claim.",
    }
