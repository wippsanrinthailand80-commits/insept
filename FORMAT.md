# Open Roleplay Text Format (markdown + emotion + emoji + images)

Everything in this project is **open-weight / openly licensed** (see `LICENSE`).
The tokenizer JSON, vocabularies, scripts, and generated corpora can be reused,
modified, and redistributed. No proprietary format is required.

## Design goal

A single, plain-text markdown format that carries:

1. the conversation structure (chat control tokens),
2. an emotion label,
3. an action / body-language cue,
4. emojis,
5. optional images with alt text,
6. standard markdown emphasis.

This lets a small model focus on words while the **expression layer**
(`scripts/expression.py`) handles emotional presentation. You can edit the
emotion map without retraining the tokenizer.

## Tokens

| Token | Meaning |
|---|---|
| `<|user|>` `<|assistant|>` `<|system|>` | chat role boundaries |
| `<|end|>` | end of a turn |
| `<|image|>` | image placeholder / alt-text follows |
| `<|action|>` | action / body-language cue |
| `<|poem|>` | marks a synthetic poem exercise in training data |
| `<|markdown|>` | marks a markdown-formatting example |
| `[PAD] [UNK] [BOS] [EOS] [CLS] [SEP] [MASK]` | standard special tokens |

Emojis are **single, non-special tokens** (100 entries in `scripts/emoji_set.py`),
so they cost 1 token each and survive `decode(..., skip_special_tokens=True)`.

Emotion tags are plain text: `[joy]`, `[love]`, `[sad]`, `[shy]`, `[playful]`,
`[calm]`, `[surprise]`, `[curious]`, `[anger]`, `[fear]`, `[proud]`, `[neutral]`.
(They are deliberately plain text, not special tokens, so they stay editable.)

## Examples

Thai:

```markdown
<|user|>สวัสดีครับ วันนี้เป็นอย่างไรบ้าง<|end|>
<|assistant|>[joy] *ยิ้มกว้าง* **สวัสดี!** ดีใจมากที่ได้เจอ 😊

![สวนในยามเช้า](garden.png)<|end|>
```

English:

```markdown
<|user|>Hello, how are you today?<|end|>
<|assistant|>[love] *hugs you tightly* **I missed you** 💕

![a quiet library at night](library.jpg)<|end|>
```

Poem exercises in the training corpus (not something the bot must recite):

```text
<|poem|>
ดอกไม้ในยามเช้า
ลมพัดมาตามสาย
...
```

## Using the expression layer

```python
from expression import express, training_format, parse

out = express("สวัสดี วันนี้เป็นอย่างไรบ้าง", emotion="joy", lang="th",
              image="garden.png", alt="สวนในยามเช้า")
# "*ยิ้มกว้าง* สวัสดี วันนี้เป็นอย่างไรบ้าง 😊\n\n![สวนในยามเช้า](garden.png)"

dataset_line = training_format("สวัสดี", "joy", lang="th")
# "[joy] *ยิ้มกว้าง* สวัสดี 😊"

parse(dataset_line)
# {'emotion': 'joy', 'images': [], 'actions': ['ยิ้มกว้าง'], ...}
```

To add an emotion: add one entry to `EMOTIONS` in `scripts/expression.py`
(`emoji`, `th` action, `en` action) and add the tag to your corpus templates.
No tokenizer retraining is required for the tag itself.

## Additional roleplay output types

`src/roleplay_coding.py` adds reusable markdown-native renderers + tests.
Everything remains plain UTF-8 markdown; byte-level BPE can encode it and
markdown-capable UIs can render it. No pretrained weights are implied.

### Conversation / emotional types
```text
dialogue      → **Aria:** *ยิ้ม* สวัสดี 😊
action        → *Aria ยิ้มและเอื้อมมือ*
narration     → > ...                          quote-style narration
thought       → [thought] *...*               private / inner thought
emotion       → [joy] *...* 😊               uses expression.EMOTIONS
scene         → ## Scene + Time/Place/Mood/Characters/Goal
ooc           → (( **OOC:** ... ))            out-of-character
whisper       → *Aria whispers:* ...          quiet / side note
status        → **Status** + Mood + Relationship + bars + Goal + Condition
image         → ![alt](image.png)
poem          → <|poem|> + verses
memory        → [memory] ...
relationship  → **Status** + Relationship + meters
markdown      → raw markdown
code          → fenced code block
qramola       → QRaMola `k1=1^2(1)|k2=4^3(2)`
```
Constants: `ROLEPLAY_TYPES`, `CODE_LANGUAGES`, `EMOTION_TAGS`.
Renderers: `render_dialogue`, `render_action`, `render_scene`, `render_status`,
`render_code_block`, `render_transcript`, `render_roleplay`, `Scene`, `Status`.

Emotion tags from `scripts/expression.py`: `joy`, `love`, `sad`, `shy`,
`playful`, `calm`, `surprise`, `curious`, `anger`, `fear`, `proud`, `neutral`.
Relationship/status fields are simple markdown meters, not model weights.

### Fenced-code types
```text
python, javascript, typescript, json, markdown, bash, sql, html, css,
text, thai, qramola
```
Any language tag is passed through safely; listed types are guaranteed in
`CODE_LANGUAGES`. `render_code_block()` chooses `~~~` if code itself contains
a triple-backtick fence. Actual `json` output uses a ` ```json ` fence;
` ```markdown ` blocks in this document only wrap illustrative text.

Examples: `examples/roleplay_coding_sample.md`. Regression test:
`tests/test_roleplay_coding.py`. The test also checks tokenizer round-trip for
scene/status/code/dialogue/QRaMola output.

```python
from roleplay_coding import render_roleplay

render_roleplay("scene", metadata={"place": "ร้านกาแฟ", "mood": "เขิน"})
render_roleplay("status", metadata={"affection": 72, "trust": 65})
render_roleplay("code", "print(1)", metadata={"language": "python"})
render_roleplay("dialogue", "สวัสดี", speaker="Aria", emotion="joy", lang="th")
```

## Important caveat

The poems and compounds in `data/enriched_corpus.txt` are **mechanical word
composition** used to teach the tokenizer more vocabulary combinations. They
are not real Thai literature or natural conversation, and the bot is **not
required** to generate poems when chatting. A production model still needs real
conversation data. Added formatting improves output structure; it doesn't create
model capability or safety by itself.
