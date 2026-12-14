"""V4 data expansion: HF presets -> chat.jsonl / lm.txt, offline."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, "scripts")

import prepare_v4_data as prep  # noqa: E402


def test_convert_squad_row():
    row = {
        "context": "กรุงเทพฯ เป็นเมืองหลวงของประเทศไทย",
        "question": "เมืองหลวงของไทยคืออะไร",
        "answers": {"text": ["กรุงเทพฯ"], "answer_start": [0]},
    }
    messages = prep.convert_row(row, {"format": "squad"})
    assert messages[-1] == {"role": "assistant", "content": "กรุงเทพฯ"}
    assert "จากบทความ:" in messages[1]["content"]
    assert "คำถาม: เมืองหลวงของไทยคืออะไร" in messages[1]["content"]


def test_convert_messages_passthrough_and_rejects_non_list():
    messages = [{"role": "user", "content": "สวัสดี"}, {"role": "assistant", "content": "ครับ"}]
    assert prep.convert_row({"messages": messages}, {"format": "messages"}) == messages
    assert prep.convert_row({"messages": "not-a-list"}, {"format": "messages"}) is None


def test_convert_alpaca_and_dolly():
    alpaca = prep.convert_row(
        {"instruction": "อธิบาย RAG", "input": "สั้น ๆ", "output": "RAG คือการค้นคืนก่อนสร้างคำตอบ"},
        {"format": "instruction"},
    )
    assert alpaca[1]["content"] == "อธิบาย RAG\n\nสั้น ๆ"
    dolly = prep.convert_row(
        {"instruction": "ตอบ", "context": "บริบท", "response": "คำตอบ"},
        {"format": "dolly"},
    )
    assert dolly[1]["content"] == "ตอบ\n\nบริบท"
    assert prep.convert_row({"instruction": "", "input": "", "output": "x"}, {"format": "instruction"}) is None


def test_thai_ratio_and_filters():
    assert prep.thai_ratio("ภาษาไทย") == 1.0
    assert prep.thai_ratio("English only") == 0.0
    chat = [{"role": "assistant", "content": "นี่คือคำตอบภาษาไทยที่ยาวพอ"}]
    assert prep.valid_chat(chat, min_chars=5, thai_only=True)
    assert prep.valid_chat(chat, min_chars=5, thai_only=False)
    assert not prep.valid_chat([{"role": "user", "content": "x"}], min_chars=1, thai_only=False)
    assert not prep.valid_text("สั้น", min_chars=10, thai_only=True, min_thai_ratio=0.2)
    assert prep.valid_text("ภาษาไทย" * 10, min_chars=10, thai_only=True, min_thai_ratio=0.2)


def _write_jsonl(path: Path, rows):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_cli_builds_streams_and_manifest(tmp_path, monkeypatch):
    chat_src = tmp_path / "chat.jsonl"
    lm_src = tmp_path / "lm.jsonl"
    _write_jsonl(chat_src, [
        {"messages": [{"role": "user", "content": "สวัสดีครับ"}, {"role": "assistant", "content": "สวัสดีเช่นกัน"}]},
        {"messages": [{"role": "user", "content": "สวัสดีครับ"}, {"role": "assistant", "content": "สวัสดีเช่นกัน"}]},  # dup
        {"messages": [{"role": "user", "content": "no assistant"}]},
    ])
    _write_jsonl(lm_src, [
        {"text": "ภาษาไทยเป็นภาษาที่มีเสียงวรรณยุกต์และเขียนต่อเนื่องกัน"},
        {"text": "too short"},
    ])
    presets = {
        "chat": [{"name": "local-chat", "path": str(chat_src), "format": "messages",
                  "license": "test", "thai_only": True}],
        "lm": [{"name": "local-lm", "path": str(lm_src), "format": "plain",
                "license": "test", "thai_only": True, "min_thai_ratio": 0.2}],
    }
    presets_path = tmp_path / "presets.json"
    presets_path.write_text(json.dumps(presets), encoding="utf-8")
    out = tmp_path / "out"

    monkeypatch.setattr(sys, "argv", [
        "prepare_v4_data.py", "--presets", str(presets_path), "--out-dir", str(out),
        "--min-chat-chars", "5", "--min-lm-chars", "10",
    ])
    prep.main()

    rows = [json.loads(line) for line in (out / "chat.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["messages"][-1]["role"] == "assistant"
    assert rows[0]["meta"]["source"] == "local-chat"
    assert "ภาษาไทย" in (out / "lm.txt").read_text(encoding="utf-8")

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["chat_rows"] == 1
    assert manifest["chat"][0]["used"] == 1
    assert manifest["chat"][0]["skipped"] == 2


def test_repo_presets_are_valid_json():
    presets = json.loads((Path("data") / "v4_sources.json").read_text(encoding="utf-8"))
    assert presets["chat"] and presets["lm"]
    for spec in presets["chat"] + presets["lm"]:
        assert "name" in spec
        assert ("repo" in spec) != ("path" in spec)
        assert spec.get("license"), f"{spec['name']} must declare a license"
