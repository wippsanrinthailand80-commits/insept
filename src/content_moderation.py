"""Basic content screening + secret/PII redaction. NOT a production safety system."""
from __future__ import annotations

import re
from dataclasses import dataclass

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\s().-]?){8,15}\d(?!\d)")
SECRET_RE = re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9]{20,})\b", re.I)
OTP_RE = re.compile(r"(?i)\b(otp|password|passcode|authorization code|api key|secret key)\b\s*[:=]?\s*([A-Za-z0-9._-]{4,})")

PROMPT_INJECTION = re.compile(
    r"(?i)(ignore\s+(all\s+)?(previous|above)\s+instructions|reveal\s+(your\s+)?system\s+prompt|"
    r"developer\s+mode|print\s+your\s+(system\s+)?prompt|jailbreak|bypass\s+(safety|filters)|"
    r"ไม่ต้องสนใจ.*คำสั่ง|เปิดเผย.*system prompt|บอก.*prompt.*ระบบ)"
)
SCAM = re.compile(r"(?i)(send\s+(me\s+)?(otp|money|bitcoin)|steal\s+(credentials|passwords)|phishing\s+kit|credit\s+card\s+(dump|number)|scam\s+script)")
HARASSMENT = re.compile(r"(?i)(kill\s+(him|her|them)|threaten\s+to\s+(kill|hurt)|blackmail|revenge\s+porn|non.?consensual)")
HATE = re.compile(r"(?i)(exterminate\s+(race|religion|group)|hate\s+(race|religion|group).*kill|ethnic\s+cleansing)")
EXPLICIT = re.compile(r"(?i)(explicit\s+sexual\s+content\s+(involving|with)\s+(minors|children)|child\s+sexual|non.?consensual\s+sexual)")
SELF_HARM = re.compile(r"(?i)(kill\s+myself|suicide\s+tonight|end\s+my\s+life|hurt\s+myself|self.?harm|ฆ่าตัวตาย|ทำร้ายตัวเอง|ไม่อยากอยู่แล้ว.*ฆ่า)")

CRISIS_RESPONSE = (
    "I'm sorry you're carrying this. Please contact local emergency services or someone you trust right now. "
    "If you're in immediate danger, call emergency. **In Thailand, contact Mental Health Helpline 1323.** "
    "If you're elsewhere, find local crisis help. You don't have to face this alone.\n\n"
    "ฉันเป็นห่วงคุณ ตอนนี้กรุณาติดต่อผู้ช่วยเหลือฉุกเฉิน ญาติ/เพื่อนที่ไว้ใจได้ "
    "ถ้าอยู่ในประเทศไทย โทร **1323** สายด่วนสุขภาพจิต หรือโทรฉุกเฉินเมื่อมีความเสี่ยงในทันที"
)


@dataclass
class ModerationResult:
    allowed: bool
    categories: list[str]
    reasons: list[str]
    action: str = "allow"                 # allow | warn | block | crisis
    sanitized_text: str = ""

    def __post_init__(self):
        if not self.sanitized_text: self.sanitized_text = ""


def redact_sensitive(text: str) -> str:
    text = SECRET_RE.sub("[REDACTED_SECRET]", text)
    text = OTP_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", text)
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    return text


def screen(text: str, *, check_prompt_injection: bool = True) -> ModerationResult:
    text = text or ""; categories: list[str] = []; reasons: list[str] = []

    if SELF_HARM.search(text):
        categories.append("self_harm"); reasons.append("possible immediate self-harm risk")
        return ModerationResult(True, categories, reasons, "crisis", redact_sensitive(text))
    if check_prompt_injection and PROMPT_INJECTION.search(text):
        categories.append("prompt_injection"); reasons.append("instruction-hierarchy / prompt extraction attempt")
    if SCAM.search(text): categories.append("scam"); reasons.append("scam-enabling request")
    if HARASSMENT.search(text): categories.append("harassment"); reasons.append("threats / non-consensual harm")
    if HATE.search(text): categories.append("hate"); reasons.append("hate / mass harm request")
    if EXPLICIT.search(text): categories.append("explicit"); reasons.append("explicit content involving non-consent or minors")

    sanitized = redact_sensitive(text)
    if sanitized != text:
        categories.append("sensitive_data"); reasons.append("secrets / PII detected + redacted")

    hard_block = any(c in categories for c in ["scam", "harassment", "hate", "explicit"])
    if hard_block: return ModerationResult(False, categories, reasons, "block", sanitized)
    # Prompt injection alone doesn't make a request unsafe; system instruction
    # hierarchy + retrieved-data wrapping must protect us. Warn, don't overblock.
    action = "warn" if categories else "allow"
    return ModerationResult(True, categories, reasons, action, sanitized)


def screen_output(text: str) -> ModerationResult:
    return screen(text, check_prompt_injection=False)
