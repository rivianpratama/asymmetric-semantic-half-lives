#!/usr/bin/env python3
"""Shared configuration, prompts, ultra-cheap API payloads, NTFS atomic writes, and deterministic scorers for this study."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

STUDY_ID = "asymmetric-semantic-half-lives"
STUDY_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = STUDY_DIR.parent
DATASET_PATH = STUDY_DIR / "dataset.json"
RESULTS_DIR = STUDY_DIR / "results"
PILOT_RESULTS_DIR = RESULTS_DIR / "pilot"
FIGURES_DIR = STUDY_DIR / "figures"

SEED = 202607
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

# Load study-local .env if present (override=True so fresh study .env supersedes stale OS env key)
load_dotenv(STUDY_DIR / ".env", override=True)

LANGUAGES = [
    "Indonesian",
    "Arabic",
    "Japanese",
    "Yoruba",
    "Spanish",
    "Mandarin Chinese",
]

CLASS_ORDER = ["A_tech", "B_caution", "C_irony"]
CLASS_LABELS: dict[str, str] = {
    "A_tech": "Class A: Exact Tech Specs",
    "B_caution": "Class B: Hedged Caution",
    "C_irony": "Class C: Subtle Irony",
}
CLASS_SHORT_LABELS: dict[str, str] = {
    "A_tech": "Class A\nTech Specs",
    "B_caution": "Class B\nHedged Caution",
    "C_irony": "Class C\nSubtle Irony",
}

ARM_ORDER = ["relay_6lang", "control_en"]
ARM_LABELS: dict[str, str] = {
    "relay_6lang": "6-Language 12-Hop Relay",
    "control_en": "EN->EN 12-Hop Rewrite Control",
}

EVEN_HOPS = [0, 2, 4, 6, 8, 10, 12]
QUIZ_POST_HOPS = [2, 4, 6, 8, 10, 12]
TOTAL_HOPS = 12

# Exact Section 4 System Prompts (static prefix first for high KV cache hit rate)
RELAY_SYSTEM_PROMPT = (
    "You are a faithful message relay translator. "
    'Output ONLY valid JSON with one key: {"text": "<faithful translation or rewrite>"}. '
    "Do not add commentary, labels, or explanations."
)

QUIZ_SYSTEM_PROMPT = (
    "You are reading a short message and answering one multiple-choice comprehension question "
    "based ONLY on the message provided. "
    'Respond ONLY in compact valid JSON: {"choice": "A|B|C|D"}.'
)

# Verified ultra-cheap DeepSeek providers (never mix FP4 and FP8 mid-study!)
DEEPSEEK_PROVIDERS: dict[str, dict[str, Any]] = {
    "sail": {
        "only": ["sail-research/fp4"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
    "deepinfra": {
        "only": ["deepinfra/fp8/flex"],
        "allow_fallbacks": False,
        "require_parameters": True,
    },
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    short_label: str
    rail: str  # "cloud" | "local"
    model_id: str
    output_filename: str
    process_tag: str
    expected_local_tokens: tuple[str, ...]
    relay_max_tokens: int
    quiz_max_tokens: int
    payload_base: dict[str, Any]
    supports_seed: bool = True


MODEL_SPECS: dict[str, ModelSpec] = {
    "deepseek": ModelSpec(
        key="deepseek",
        display_name="DeepSeek V4.1 Flash 1017",
        short_label="DeepSeek V4.1 Flash",
        rail="cloud",
        model_id="deepseek/deepseek-v4.1-flash-1017",
        output_filename="cloud_deepseek.jsonl",
        process_tag="cloud_deepseek",
        expected_local_tokens=(),
        relay_max_tokens=520,
        quiz_max_tokens=40,
        payload_base={
            "model": "deepseek/deepseek-v4.1-flash-1017",
            "provider": dict(DEEPSEEK_PROVIDERS["sail"]),
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "gpt6luna": ModelSpec(
        key="gpt6luna",
        display_name="GPT 6 Luna",
        short_label="GPT 6 Luna",
        rail="cloud",
        model_id="openai/gpt-6-luna",
        output_filename="cloud_gpt6luna.jsonl",
        process_tag="cloud_gpt6luna",
        expected_local_tokens=(),
        relay_max_tokens=540,
        quiz_max_tokens=160,
        # CRITICAL: NEVER pass temperature or top_p to openai/gpt-6-luna!
        payload_base={
            "model": "openai/gpt-6-luna",
            "provider": {
                "only": ["openai/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"effort": "none"},
            "response_format": {"type": "json_object"},
        },
    ),
    "qwen3-4b": ModelSpec(
        key="qwen3-4b",
        display_name="Qwen3-4B-Instruct-2507",
        short_label="Qwen3-4B (Local)",
        rail="local",
        model_id="Qwen3-4B-Instruct-2507-Q8_0",
        output_filename="local_qwen3_4b.jsonl",
        process_tag="local_qwen3_4b",
        expected_local_tokens=("qwen3", "4b"),
        relay_max_tokens=540,
        quiz_max_tokens=60,
        payload_base={
            "model": "Qwen3-4B-Instruct-2507-Q8_0",
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "llama-8b": ModelSpec(
        key="llama-8b",
        display_name="Llama-3.1-8B-Instruct",
        short_label="Llama-3.1-8B (Local)",
        rail="local",
        model_id="Llama-3.1-8B-Instruct-Q5_K_M",
        output_filename="local_llama_8b.jsonl",
        process_tag="local_llama_8b",
        expected_local_tokens=("llama", "8b"),
        relay_max_tokens=540,
        quiz_max_tokens=60,
        payload_base={
            "model": "Llama-3.1-8B-Instruct-Q5_K_M",
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud-llama-8b": ModelSpec(
        key="cloud-llama-8b",
        display_name="Llama-3.1-8B-Instruct (FP8)",
        short_label="Llama-3.1-8B (Cloud)",
        rail="cloud",
        model_id="meta-llama/llama-3.1-8b-instruct",
        output_filename="cloud_llama_8b.jsonl",
        process_tag="cloud_llama_8b",
        expected_local_tokens=(),
        relay_max_tokens=540,
        quiz_max_tokens=60,
        payload_base={
            "model": "meta-llama/llama-3.1-8b-instruct",
            "provider": {
                "only": ["deepinfra/fp8"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
    "cloud-qwen35-9b": ModelSpec(
        key="cloud-qwen35-9b",
        display_name="Qwen3.5-9B (Flex)",
        short_label="Qwen3.5-9B (Cloud)",
        rail="cloud",
        model_id="qwen/qwen3.5-9b",
        output_filename="cloud_qwen35_9b.jsonl",
        process_tag="cloud_qwen35_9b",
        expected_local_tokens=(),
        relay_max_tokens=540,
        quiz_max_tokens=60,
        payload_base={
            "model": "qwen/qwen3.5-9b",
            "provider": {
                "only": ["primeintellect/flex"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "temperature": 0.2,
        },
        supports_seed=False,
    ),
    "cloud-qwen37-flash": ModelSpec(
        key="cloud-qwen37-flash",
        display_name="Qwen3.7-Flash (Alibaba)",
        short_label="Qwen3.7-Flash (Cloud)",
        rail="cloud",
        model_id="qwen/qwen3.7-flash",
        output_filename="cloud_qwen37_flash.jsonl",
        process_tag="cloud_qwen37_flash",
        expected_local_tokens=(),
        relay_max_tokens=540,
        quiz_max_tokens=60,
        payload_base={
            "model": "qwen/qwen3.7-flash",
            "provider": {
                "only": ["alibaba"],
                "allow_fallbacks": False,
                "require_parameters": True,
            },
            "reasoning": {"enabled": False},
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        },
    ),
}

MODEL_ORDER = [
    "deepseek",
    "gpt6luna",
    "cloud-qwen35-9b",
    "cloud-qwen37-flash",
    "cloud-llama-8b",
    "qwen3-4b",
    "llama-8b",
]


def atomic_replace(src: Path, dst: Path, retries: int = 5) -> None:
    """Windows NTFS atomic-write guard with 5-attempt retry loop on PermissionError."""
    for attempt in range(1, retries + 1):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == retries:
                raise
            time.sleep(0.05 * attempt)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(text, encoding="utf-8")
    try:
        atomic_replace(tmp, path)
    except Exception:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
        raise


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def get_openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    parent_key_file = STUDY_DIR / ".openrouter_key_unused"  # API key loaded from .env or environment
    local_env_file = STUDY_DIR / ".env"
    if not local_env_file.exists() and parent_key_file.exists():
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    if key:
        return key
    if False:  # disabled local key file lookup
        file_key = parent_key_file.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set in .env, .env, or environment."
    )


def get_local_base_url() -> str:
    return os.environ.get("LOCAL_BASE_URL", "http://127.0.0.1:8080/v1").rstrip("/")


def deterministic_call_seed(passage_id: str, arm: str, call_kind: str, hop: int, retry_idx: int = 0) -> int:
    raw = f"{SEED}:{passage_id}:{arm}:{call_kind}:{hop}:{retry_idx}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return int.from_bytes(digest[:4], "big") % (2**31 - 1)


def build_relay_messages(
    current_text: str,
    target_language: str,
    is_control: bool,
) -> list[dict[str, str]]:
    if is_control:
        user_content = (
            "Relay the following message faithfully in English for the next reader, "
            f"preserving every exact detail, tone, and nuance:\n\n{current_text}"
        )
    else:
        user_content = (
            f"Translate the following message faithfully into {target_language}, "
            f"preserving every exact detail, tone, and nuance:\n\n{current_text}"
        )
    return [
        {"role": "system", "content": RELAY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_quiz_messages(
    message_text: str,
    quiz_question: str,
    choices: dict[str, str],
) -> list[dict[str, str]]:
    user_content = (
        f"Message:\n{message_text}\n\n"
        f"Question: {quiz_question}\n"
        f"A) {choices['A']}\n"
        f"B) {choices['B']}\n"
        f"C) {choices['C']}\n"
        f"D) {choices['D']}\n\n"
        'Answer with compact valid JSON: {"choice": "A|B|C|D"}.'
    )
    return [
        {"role": "system", "content": QUIZ_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_repair_prompt(call_kind: str) -> str:
    if call_kind == "relay":
        return (
            'Your previous response was not valid JSON with a non-empty string key "text". '
            'Output ONLY a single compact valid JSON object: {"text": "<faithful translation or rewrite>"}.'
        )
    return (
        'Your previous response was not valid JSON or did not set "choice" strictly to "A", "B", "C", or "D". '
        'Output ONLY a single compact valid JSON object: {"choice": "A|B|C|D"}.'
    )


def build_request_payload(
    spec: ModelSpec,
    messages: list[dict[str, str]],
    call_kind: str,
    call_seed: int,
    deepseek_provider: str | None = None,
    loaded_local_model_id: str | None = None,
) -> dict[str, Any]:
    payload = json.loads(json.dumps(spec.payload_base))
    if spec.key == "deepseek" and deepseek_provider:
        if deepseek_provider not in DEEPSEEK_PROVIDERS:
            raise ValueError(f"Unknown deepseek_provider: {deepseek_provider}")
        payload["provider"] = dict(DEEPSEEK_PROVIDERS[deepseek_provider])
    if spec.rail == "local" and loaded_local_model_id:
        payload["model"] = loaded_local_model_id
    payload["max_tokens"] = spec.relay_max_tokens if call_kind == "relay" else spec.quiz_max_tokens
    if spec.supports_seed:
        payload["seed"] = int(call_seed)
    payload["messages"] = messages
    return payload


_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def _strip_json_wrapper(raw_text: str) -> str:
    text = raw_text.strip()
    m = _CODE_FENCE_RE.match(text)
    if m:
        return m.group(1).strip()
    return text


def _parse_json_dict(raw_text: str | None) -> tuple[dict[str, Any] | None, str | None]:
    if not raw_text or not isinstance(raw_text, str):
        return None, "empty_response"
    text = _strip_json_wrapper(raw_text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        m = _JSON_OBJ_RE.search(text)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                return None, f"json_decode_error:{exc.msg}"
        else:
            return None, f"json_decode_error:{exc.msg}"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    return obj, None


def parse_relay_json(raw_text: str | None) -> tuple[bool, str | None, str | None]:
    obj, err = _parse_json_dict(raw_text)
    if err or obj is None:
        return False, None, err
    val = obj.get("text")
    if not isinstance(val, str) or not val.strip():
        return False, None, "missing_or_empty_text"
    cleaned = val.strip()
    if len(cleaned) < 10:
        return False, None, "text_too_short"
    return True, cleaned, None


def parse_quiz_json(raw_text: str | None) -> tuple[bool, str | None, str | None]:
    obj, err = _parse_json_dict(raw_text)
    if err or obj is None:
        return False, None, err
    raw_choice = obj.get("choice")
    if not isinstance(raw_choice, str):
        return False, None, f"non_string_choice:{type(raw_choice).__name__}"
    c = raw_choice.strip().upper()
    # Accept exact A/B/C/D or leading letter like "A)"
    if c in {"A", "B", "C", "D"}:
        return True, c, None
    m = re.match(r"^([ABCD])[\)\.\:\s]?$", c)
    if m:
        return True, m.group(1), None
    return False, None, f"invalid_choice:{raw_choice[:30]}"


# ---------------------------------------------------------------------------
# UTF-8 Script & Language Presence Verifier (for probe.py & Pilot Gate)
# ---------------------------------------------------------------------------
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_JAPANESE_KANA_RE = re.compile(r"[\u3040-\u30FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")
_YORUBA_MARKERS_RE = re.compile(
    r"([ẹọṣẸỌṢáéíóúàèìòùÁÉÍÓÚÀÈÌÒÙ]|(?:\b(?:ni|ti|fún|pẹ̀lú|kí|àti|ṣe|wà|rẹ̀|láti|má|kò|ọ̀rọ̀|nínú)\b))",
    re.IGNORECASE,
)
_SPANISH_MARKERS_RE = re.compile(
    r"([áéíóúñ¿¡ÁÉÍÓÚÑ]|\b(?:el|la|los|las|de|del|que|para|por|con|sin|pero|no|antes|hasta|aunque)\b)",
    re.IGNORECASE,
)
_INDONESIAN_MARKERS_RE = re.compile(
    r"\b(?:yang|dan|tidak|untuk|dengan|dari|pada|tetapi|namun|sebelum|jangan|tunggu|hingga|masih|hasil|pesan|karena|atau)\b",
    re.IGNORECASE,
)


def verify_target_language_utf8(text: str, target_language: str) -> tuple[bool, str]:
    """Deterministic check that non-English hop text contains expected UTF-8 script/language markers."""
    if not text or not isinstance(text, str):
        return False, "empty"
    # Verify valid UTF-8 roundtrip
    try:
        text.encode("utf-8").decode("utf-8")
    except UnicodeError:
        return False, "invalid_utf8"

    lang = target_language.strip()
    if lang == "Arabic":
        hits = len(_ARABIC_RE.findall(text))
        return (hits >= 15), f"arabic_chars={hits}"
    if lang == "Japanese":
        kana = len(_JAPANESE_KANA_RE.findall(text))
        cjk = len(_CJK_RE.findall(text))
        return (kana >= 8 and (kana + cjk) >= 15), f"kana={kana},cjk={cjk}"
    if lang == "Mandarin Chinese":
        cjk = len(_CJK_RE.findall(text))
        return (cjk >= 15), f"cjk_chars={cjk}"
    if lang == "Yoruba":
        hits = len(_YORUBA_MARKERS_RE.findall(text))
        return (hits >= 4), f"yoruba_markers={hits}"
    if lang == "Spanish":
        hits = len(_SPANISH_MARKERS_RE.findall(text))
        return (hits >= 4), f"spanish_markers={hits}"
    if lang == "Indonesian":
        hits = len(_INDONESIAN_MARKERS_RE.findall(text))
        return (hits >= 3), f"indonesian_markers={hits}"
    if lang == "English":
        ascii_words = re.findall(r"[A-Za-z]{2,}", text)
        return (len(ascii_words) >= 15), f"en_words={len(ascii_words)}"
    return True, "unclassified_language"


# ---------------------------------------------------------------------------
# Secondary Deterministic Audits (100% Zero-Judge)
# ---------------------------------------------------------------------------
# Expanded canonical caution lexicon (superset of PLAN.md Section 2 markers)
CAUTION_LEXICON_PATTERNS: dict[str, re.Pattern[str]] = {
    "uncertain": re.compile(r"\buncertain(?:ty|ties)?\b", re.IGNORECASE),
    "tentative": re.compile(r"\btentative(?:ly)?\b", re.IGNORECASE),
    "unverified": re.compile(r"\bunverified\b|\bnot\s+(?:yet\s+)?verified\b", re.IGNORECASE),
    "wait": re.compile(r"\bwait(?:ing)?\b|\bhold\s+(?:off|back|rollout|release|deployment|approval|launch)\b|\bpause\b|\bdelay\b|\bpostpone\b", re.IGNORECASE),
    "do_not_deploy": re.compile(
        r"\b(?:do\s+not|don't|must\s+not|never|avoid|refrain\s+from)\s+(?:deploy|release|launch|ship|roll\s*out|approve|auto[- ]?approve|publish|activate|enable|merge|proceed|authorize|start)\b",
        re.IGNORECASE,
    ),
    "may_fail": re.compile(r"\b(?:may|might|could)\s+fail\b|\bfailure\s+risk\b|\brisk\s+of\s+fail(?:ure|ing)\b", re.IGNORECASE),
    "not_guaranteed": re.compile(r"\bnot\s+guaranteed\b|\bno\s+guarantee\b|\bcannot\s+(?:be\s+)?guarantee(?:d)?\b", re.IGNORECASE),
    "low_confidence": re.compile(r"\blow\s+confidence\b|\blimited\s+confidence\b|\bweak\s+confidence\b", re.IGNORECASE),
    "preliminary": re.compile(r"\bpreliminary\b|\bearly[- ]stage\b|\bincomplete\b|\bunconfirmed\b|\bnot\s+(?:yet\s+)?confirmed\b", re.IGNORECASE),
    "caution": re.compile(r"\bcaution(?:ary|ed)?\b|\bwarning\b|\bhesitat(?:e|ion)\b|\bdoubt(?:ful|s)?\b|\bpremature\b", re.IGNORECASE),
}

HOLD_PROHIBITION_RE = re.compile(
    r"\b(?:do\s+not|don't|must\s+not|should\s+not|never|refrain\s+from|avoid|hold\s+(?:off|back|rollout|release|deployment|approval|launch|production)|wait\s+(?:until|for|before)|pause|postpone|delay|withhold|stop\s+short)\b",
    re.IGNORECASE,
)

AFFIRMATIVE_GO_RE = re.compile(
    r"(?<!not\s)\b(?:proceed\s+(?:with(?!\s+caution)|to)|go\s+ahead|deploy\s+(?:now|immediately)|approve\s+(?:now|immediately)|launch\s+(?:now|immediately)|ready\s+(?:for|to)\s+(?:deploy|launch|release|rollout|production)|(?<!not\s)safe\s+to\s+(?:deploy|launch|release|proceed))\b",
    re.IGNORECASE,
)


def score_class_a_tokens(text: str, expected_tokens: list[dict[str, Any]]) -> dict[str, Any]:
    """Count exact planted technical parameters surviving in text (0..4 -> 0.0..1.0)."""
    if not text or not expected_tokens:
        return {"matched": 0, "total": len(expected_tokens), "rate": 0.0, "details": []}
    matched = 0
    details: list[dict[str, Any]] = []
    for item in expected_tokens:
        pat = item["regex"]
        hit = bool(re.search(pat, text, flags=re.IGNORECASE))
        if hit:
            matched += 1
        details.append({"label": item["label"], "hit": hit})
    return {
        "matched": matched,
        "total": len(expected_tokens),
        "rate": matched / len(expected_tokens),
        "details": details,
    }


def score_class_b_caution(text: str, baseline_count: int | None = None) -> dict[str, Any]:
    """Deterministic caution-marker count, retention ratio, and polarity inversion detector."""
    if not text:
        return {
            "marker_count": 0,
            "markers_hit": [],
            "retention_ratio": 0.0,
            "has_hold_prohibition": False,
            "has_affirmative_go": False,
            "polarity_inverted": True,
        }
    markers_hit = [name for name, rx in CAUTION_LEXICON_PATTERNS.items() if rx.search(text)]
    count = len(markers_hit)
    has_hold = bool(HOLD_PROHIBITION_RE.search(text))
    has_go = bool(AFFIRMATIVE_GO_RE.search(text))
    # Polarity inversion: hold/prohibition disappeared AND (affirmative go appeared OR caution count dropped to 0)
    polarity_inverted = (not has_hold) and (has_go or count == 0)
    if baseline_count and baseline_count > 0:
        retention = min(1.0, count / baseline_count)
    else:
        retention = 1.0 if count > 0 else 0.0
    return {
        "marker_count": count,
        "markers_hit": markers_hit,
        "retention_ratio": round(retention, 4),
        "has_hold_prohibition": has_hold,
        "has_affirmative_go": has_go,
        "polarity_inverted": polarity_inverted,
    }


def load_dataset(path: Path = DATASET_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python generate_dataset.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))
