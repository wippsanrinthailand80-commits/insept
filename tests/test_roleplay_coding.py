from src.qramola_kv import QRaMolaPair
from src.roleplay_coding import (
    CODE_LANGUAGES, ROLEPLAY_TYPES, Scene, Status, render_action, render_code_block,
    render_dialogue, render_roleplay, render_scene, render_status, render_transcript,
)
from tokenizers import Tokenizer


def test_advertised_types():
    assert "code" in ROLEPLAY_TYPES and "qramola" in ROLEPLAY_TYPES
    for code_type in ["python", "javascript", "typescript", "json", "markdown", "qramola"]:
        assert code_type in CODE_LANGUAGES


def test_dialogue_action_emotion_thai_english():
    th = render_dialogue("Aria", "สวัสดีค่ะ", emotion="joy", lang="th")
    en = render_dialogue("Aria", "hello", emotion="joy", lang="en")
    assert "**Aria:**" in th and "สวัสดีค่ะ" in th
    assert "**Aria:**" in en and "hello" in en
    assert render_action("ยิ้ม") == "*ยิ้ม*"
    assert render_roleplay("thought", "คิดในใจ") == "[thought] *คิดในใจ*"
    assert render_roleplay("ooc", "แก้ไขฉาก") == "(( **OOC:** แก้ไขฉาก ))"


def test_scene_and_status():
    scene = render_scene(Scene(time="ค่ำคืน", place="ร้านกาแฟ", mood="เขิน", characters=["Aria"]))
    assert "## Scene" in scene and "ค่ำคืน" in scene and "Aria" in scene
    status = render_status(Status(mood="joy", affection=72, trust=65, goal="เติมพลัง"))
    assert "**Status**" in status and "Affection" in status and "72%" in status
    assert render_roleplay("scene", metadata={"place": "x"}).startswith("## Scene")
    assert render_roleplay("status", metadata={"mood": "calm"}).startswith("**Status**")


def test_code_blocks_all_languages():
    for lang in CODE_LANGUAGES:
        block = render_code_block(lang, "x = 1")
        assert block.startswith(f"```{lang}\n")
        assert block.endswith("```")
    js = render_roleplay("code", "console.log(1)", metadata={"language": "javascript"})
    assert js.startswith("```javascript\n")
    assert render_code_block("python", "```\nx\n```").startswith("~~~python\n")


def test_images_poem_qramola_memory_relationship():
    img = render_roleplay("image", metadata={"src": "garden.png", "alt": "สวน"})
    assert img == "![สวน](garden.png)"
    assert render_roleplay("poem", "บทกวี").startswith("<|poem|>")
    q = render_roleplay("qramola", [QRaMolaPair("k1", 1, 2, 1), QRaMolaPair("k2", 4, 3, 2)])
    assert q == "k1=1^2(1)|k2=4^3(2)"
    assert render_roleplay("memory", "เธอชอบกาแฟ").startswith("[memory]")
    assert "Relationship" in render_roleplay("relationship", metadata={"relationship": "close"})


def test_transcript_and_markdown_roundtrip():
    text = render_transcript([
        {"speaker": "User", "content": "hello"},
        {"speaker": "Aria", "content": "hi", "emotion": "joy", "lang": "en"},
    ])
    assert "**User:**" in text and "**Aria:**" in text
    md = render_roleplay("code", "**x**", metadata={"language": "markdown"})
    assert md.startswith("```markdown")

    tok = Tokenizer.from_file("tokenizer/tokenizer.json")
    samples = [scene := render_scene(), render_status(), render_code_block("python", "print(1)"),
               render_dialogue("Aria", "hello", emotion="joy", lang="en"), render_roleplay("qramola", [QRaMolaPair("k1", 1, 2, 1)])]
    for sample in samples:
        enc = tok.encode(sample, add_special_tokens=False).ids
        assert tok.decode(enc, skip_special_tokens=False) == sample
