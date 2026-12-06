"""Plain-language explanation of a Yosys synthesis failure (TECHNICAL.md section 7, last bullet).

A beginner who drafted RTL through the LLM and gets a raw Yosys log back cannot act on it. This module asks the LLM to
explain the log in plain words and say what to change. It never invents an explanation: if no LLM is configured or the
call fails, it returns None together with the reason, and the caller reports exactly that. It does not fall back to a
canned message.
"""

from dataclasses import dataclass
from typing import Optional

MAX_ERROR_CHARS = 4000
MAX_RTL_CHARS = 6000

_PROMPT = (
    "A beginner wrote hardware (Verilog) code and the synthesis tool Yosys rejected it. Explain in two to four short "
    "sentences, in plain language and without jargon where possible, what went wrong and what they should change "
    "in their description or code. Quote the offending line if the log names one. Do not rewrite the whole design. "
    "Do not claim anything the log does not support.\n\n"
    "Yosys output:\n{error}\n\nThe code:\n{rtl}\n"
)


@dataclass
class Explanation:
    text: Optional[str]
    source: str  # "llm" or "unavailable"
    reason: Optional[str] = None  # why it is unavailable
    provider: Optional[str] = None
    model: Optional[str] = None


def explain_yosys_error(error_text: str, rtl_code: Optional[str] = None, api_key: Optional[str] = None) -> Explanation:
    from shared.llm_client import NoLLMCredentialsError, resolve_llm_client

    try:
        resolved = resolve_llm_client(api_key)
    except NoLLMCredentialsError as exc:
        return Explanation(None, "unavailable", f"no LLM credentials configured: {exc}")
    except Exception as exc:  # noqa: BLE001 - e.g. the openai package missing
        return Explanation(None, "unavailable", f"LLM client could not be created: {type(exc).__name__}: {exc}")

    prompt = _PROMPT.format(error=(error_text or "")[:MAX_ERROR_CHARS], rtl=(rtl_code or "(not provided)")[:MAX_RTL_CHARS])
    try:
        response = resolved.client.chat.completions.create(
            model=resolved.model, messages=[{"role": "user", "content": prompt}], temperature=0.2
        )
        text = (response.choices[0].message.content or "").strip()
    except Exception as exc:  # noqa: BLE001 - network, rate limit, bad model id: report it, do not hide it
        return Explanation(None, "unavailable", f"LLM call failed ({resolved.provider}): {type(exc).__name__}: {exc}",
                           resolved.provider, resolved.model)
    if not text:
        return Explanation(None, "unavailable", "the LLM returned an empty answer", resolved.provider, resolved.model)
    return Explanation(text, "llm", None, resolved.provider, resolved.model)
