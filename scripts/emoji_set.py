"""Shared emoji vocabulary used by the corpus builder, tokenizer, and expression layer.

These are added as single, non-special tokens after BPE training so each emoji
costs exactly 1 token and survives decoding with skip_special_tokens=True.
"""

EMOJIS = [
    "😊", "😄", "😃", "😁", "😂", "🤣", "😉", "😍", "🥰", "😘",
    "😚", "😋", "😜", "😝", "🤭", "🤗", "😇", "🙂", "😌", "😔",
    "😢", "😭", "🥺", "😞", "😟", "😕", "😣", "😖", "😤", "😡",
    "🤬", "😳", "😱", "😨", "😰", "🤯", "🤔", "🤨", "😏", "😎",
    "🥳", "😴", "🤤", "😐", "😑", "🙄", "😬", "😮", "😯", "🤐",
    "🤧", "🥵", "🥶", "🤠", "🥸", "😈", "👻", "🤖", "🎀", "✨",
    "💫", "🌟", "⭐", "🔥", "💕", "💖", "💗", "💘", "❤️", "💔",
    "💙", "💚", "💛", "🌸", "🌷", "🌹", "🌼", "🌻", "🍀", "🌿",
    "🌙", "🌈", "🌊", "🌅", "☀️", "❄️", "🐱", "🐶", "🐰", "🦋",
    "🐻", "🐼", "🦊", "🐣", "🎉", "🎁", "👍", "👏", "🙏", "💪",
]
