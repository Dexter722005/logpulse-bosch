"""Optional LLM provider selection for P4 agents.

Picks Gemini (``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``) first, then Groq
(``GROQ_API_KEY``). Returns ``(None, "rule_based")`` when no key is set, the
SDK is not installed, or ``LOGPULSE_DISABLE_LLM=1`` — callers must then use
their deterministic fallback.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Tuple

from p4_agents.data_sources import REPO_ROOT

try:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:  # python-dotenv is optional
    pass

GEMINI_MODEL = os.getenv("LOGPULSE_GEMINI_MODEL", "gemini-2.5-flash")
GROQ_MODEL = os.getenv("LOGPULSE_GROQ_MODEL", "llama-3.3-70b-versatile")
LLM_TIMEOUT_SEC = float(os.getenv("LOGPULSE_LLM_TIMEOUT", "30"))


def get_llm() -> Tuple[Optional[Any], str]:
    if os.getenv("LOGPULSE_DISABLE_LLM", "").strip() in {"1", "true", "yes"}:
        return None, "rule_based"

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if gemini_key:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL, google_api_key=gemini_key, temperature=0.1, timeout=LLM_TIMEOUT_SEC, max_retries=1
            )
            return llm, f"gemini:{GEMINI_MODEL}"
        except Exception:  # noqa: BLE001 - any SDK/config failure falls through
            pass

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        try:
            from langchain_groq import ChatGroq

            llm = ChatGroq(model=GROQ_MODEL, api_key=groq_key, temperature=0.1, timeout=LLM_TIMEOUT_SEC, max_retries=1)
            return llm, f"groq:{GROQ_MODEL}"
        except Exception:  # noqa: BLE001
            pass

    return None, "rule_based"


def invoke_json(llm: Any, system: str, user: str) -> Optional[dict]:
    """Invoke the chat model and parse the first JSON object in its reply; ``None`` on any failure."""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage

        reply = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
        text = reply.content if isinstance(reply.content, str) else "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in reply.content
        )
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        return json.loads(match.group(0)) if match else None
    except Exception:  # noqa: BLE001 - network, quota, parse errors -> fallback
        return None
