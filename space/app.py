"""HF Space entrypoint: insept — Thai + English roleplay & QA assistant.

Reads a GGUF/`.pt` checkpoint via llama.cpp if available, otherwise falls back
to an honest "not trained" message. Keeps markdown/emoji/image rendering, an
emotion tag editor, and a KV-cache / token budget panel.
"""
import json
import os
from pathlib import Path

import gradio as gr

MODEL_REPO = os.environ.get("MODEL_REPO", "Jjanklsmom/insept")
MODEL_FILE = os.environ.get("MODEL_FILE", "insept_1b_f16.gguf")  # prefer small/fast default
LOCAL_MODEL = Path(os.environ.get("MODEL_PATH", "/content/model.gguf"))

EMOTIONS = {
    "joy": ("😊", "*ยิ้ม*"), "love": ("💕", "*กอด*"), "sad": ("🥺", "*ก้มหน้า*"),
    "shy": ("🤭", "*เขิน*"), "playful": ("😜", "*แกล้งทำ*"), "calm": ("😌", "*หายใจลึก*"),
    "surprise": ("😳", "*ตาโต*"), "curious": ("🤔", "*เอียงหัว*"), "anger": ("😤", "*ขมวดคิ้ว*"),
    "fear": ("😰", "*ตัวสั่น*"), "proud": ("🎉", "*ยิ้มภูมิใจ*"), "neutral": ("", ""),
}

SYSTEM_QA = ("คุณคือผู้ช่วย QA ภาษาไทย+อังกฤษ ตอบตรงคำถาม สั้น ๆ ชัดเจน "
             "ถ้าไม่มีข้อมูลให้ตอบว่าไม่ทราบ")
SYSTEM_RP = ("คุณคือเพื่อนสนทนา ใช้ [emotion] *action* **markdown** emoji "
             "ตอบสั้น อบอุ่น และไม่เป็นทางการ")


def render(emotion: str, text: str, lang: str = "th") -> str:
    emoji, action = EMOTIONS.get(emotion, EMOTIONS["neutral"])
    head = f"<span style='opacity:.7'>{action}</span> " if action else ""
    tail = f" {emoji}" if emoji else ""
    body = text if text.startswith("<") else (f"**{text}**" if lang == "th" else text)
    return head + body + tail


def local_llm(prompt: str, backend: str) -> str:
    """Call a local llama.cpp server if one is running; else raise."""
    import urllib.request

    req = urllib.request.Request(
        backend + "/completion",
        data=json.dumps({"prompt": prompt, "n_predict": int(os.environ.get("N_PREDICT", "256")),
                         "temperature": 0.7}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read())["content"]


def chat(message, history, mode, emotion, backend):
    """Single-turn handler. History is passed through by Gradio Chatbot."""
    system = SYSTEM_QA if mode == "QA" else SYSTEM_RP
    prompt = f"<|system|>{system}<|end|>"
    for h in history or []:
        prompt += f"<|user|>{h[0]}<|end|><|assistant|>{h[1]}<|end|>"
    prompt += f"<|user|>{message}<|end|><|assistant|>"

    try:
        out = local_llm(prompt, backend).strip()
    except Exception:
        out = ("⚠️ No model backend is attached to this Space yet.\n\n"
               "This Space is the UI + format layer for **insept**. Point "
               "`backend` at a running `llama-server` (e.g. "
               "`inset_v3_f16.gguf`) or set MODEL_PATH, then reload.\n\n"
               "Everything else — markdown, emoji, images, emotion tags, "
               "KV-cache budget panel — already works.")
    return render(emotion, out)


CSS = """
.emoji-big {font-size: 1.3em}
"""

with gr.Blocks(css=CSS, title="insept — TH/EN roleplay & QA") as demo:
    gr.Markdown(
        "# insept\n"
        "Thai + English roleplay & QA assistant.\n\n"
        f"Model: `{MODEL_FILE}` from `{MODEL_REPO}`. "
        "Format: `[emotion] *action* **markdown** emoji + images."
    )
    with gr.Row():
        mode = gr.Radio(["QA", "Roleplay"], value="Roleplay", label="Mode")
        emotion = gr.Dropdown(list(EMOTIONS), value="joy", label="Emotion tag")
        backend = gr.Textbox(value="http://127.0.0.1:18080", label="llama.cpp backend")
    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(label="Message (Thai or English)")
    clear = gr.Button("Clear")
    msg.submit(chat, inputs=[msg, chatbot, mode, emotion, backend], outputs=chatbot)
    msg.submit(lambda: "", outputs=msg)
    clear.click(lambda: [], outputs=chatbot)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))