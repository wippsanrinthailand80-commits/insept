import pytest

from src.chat_masking import encode_chat_assistant_only, render_chat


class CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return type("E", (), {"ids": [ord(c) for c in text]})()

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [ord(c) for c in text]}


def test_render_chat_structure():
    assert render_chat([
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a"},
    ], add_generation_prompt=False) == "<|system|>s<|end|><|user|>u<|end|><|assistant|>a<|end|>"


def test_all_assistant_turns_only_not_just_last():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
        {"role": "assistant", "content": "A2"},
    ]
    r = encode_chat_assistant_only(msgs, CharTokenizer())
    supervised = "".join(chr(i) for i, l in zip(r["input_ids"], r["labels"]) if l != -100)
    assert "A1" in supervised and "A2" in supervised
    for leaked in ["sys", "U1", "U2", "<|system|>", "<|user|>", "<|assistant|>"]:
        assert leaked not in supervised
    # assistant `<|end|>` closers after each assistant are supervised.
    assert supervised.count("<|end|>") == 2


def test_rejects_invalid_roles_and_no_assistant():
    with pytest.raises(ValueError):
        render_chat([{"role": "bot", "content": "x"}])
    with pytest.raises(ValueError):
        encode_chat_assistant_only([{"role": "user", "content": "x"}], CharTokenizer())


def test_real_tokenizer_if_available():
    try:
        from tokenizers import Tokenizer
    except ImportError:
        return
    p = "tokenizer/tokenizer.json"
    import os
    if not os.path.exists(p): return
    tok = Tokenizer.from_file(p)
    r = encode_chat_assistant_only([
        {"role": "user", "content": "สวัสดี"},
        {"role": "assistant", "content": "สวัสดีครับ 😊"},
        {"role": "user", "content": "What?"},
        {"role": "assistant", "content": "**Answer.**"},
    ], tok)
    assert any(x != -100 for x in r["labels"])
    assert len(r["input_ids"]) == len(r["labels"])
