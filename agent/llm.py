"""
llm.py — LLM Provider with Gemini/Groq Fallback
=================================================
Provides a unified interface for LLM calls.
Primary: Google Gemini (gemini-2.0-flash)
Fallback: Groq (llama-3.1-8b-instant) when Gemini quota is exceeded.
"""

from google import genai
from groq import Groq
from config import GEMINI_API_KEY, GROQ_API_KEY, GEMINI_MODEL, GROQ_MODEL

# Configure clients
_gemini_client = genai.Client(api_key=GEMINI_API_KEY)
_groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

# Track which provider is active
_current_provider = "gemini"


def get_current_provider() -> str:
    """Return which LLM provider is currently active."""
    return _current_provider


def call_llm(prompt: str, system_prompt: str = None) -> str:
    """
    Call the LLM with automatic fallback.
    
    Tries Gemini first. If it fails (quota, rate limit, etc.),
    falls back to Groq.
    
    Args:
        prompt: The user/agent prompt
        system_prompt: Optional system instructions
    
    Returns:
        The LLM's response text
    """
    global _current_provider

    # Try Gemini first
    if _current_provider == "gemini" or not _groq_client:
        try:
            return _call_gemini(prompt, system_prompt)
        except Exception as e:
            error_str = str(e).lower()
            if any(kw in error_str for kw in ["429", "quota", "rate", "resource"]):
                print(f"[LLM] Gemini quota exceeded, switching to Groq fallback")
                _current_provider = "groq"
                if _groq_client:
                    return _call_groq(prompt, system_prompt)
                else:
                    raise RuntimeError("Gemini quota exceeded and no Groq API key configured") from e
            raise

    # Groq fallback
    return _call_groq(prompt, system_prompt)


def _call_gemini(prompt: str, system_prompt: str = None) -> str:
    """Call Google Gemini using the new google.genai SDK."""
    config = {}
    if system_prompt:
        config["system_instruction"] = system_prompt

    response = _gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=config if config else None,
    )
    return response.text


def _call_groq(prompt: str, system_prompt: str = None) -> str:
    """Call Groq (Llama)."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    response = _groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=messages,
        temperature=0.3,
        max_tokens=4096,
    )
    return response.choices[0].message.content


def call_llm_with_messages(messages: list[dict], system_prompt: str = None) -> str:
    """
    Call LLM with a full message history (for multi-turn conversation).
    
    Args:
        messages: List of {"role": "user"|"assistant", "content": "..."} dicts
        system_prompt: Optional system instructions
    
    Returns:
        The LLM's response text
    """
    global _current_provider

    # Try Gemini first
    if _current_provider == "gemini" or not _groq_client:
        try:
            return _call_gemini_multi(messages, system_prompt)
        except Exception as e:
            error_str = str(e).lower()
            if any(kw in error_str for kw in ["429", "quota", "rate", "resource"]):
                print(f"[LLM] Gemini quota exceeded, switching to Groq fallback")
                _current_provider = "groq"
                if _groq_client:
                    return _call_groq_multi(messages, system_prompt)
                else:
                    raise
            raise

    return _call_groq_multi(messages, system_prompt)


def _call_gemini_multi(messages: list[dict], system_prompt: str = None) -> str:
    """Call Gemini with multi-turn history using the new SDK."""
    # Build contents list for Gemini
    contents = []
    for msg in messages:
        role = "user" if msg["role"] == "user" else "model"
        contents.append({"role": role, "parts": [{"text": msg["content"]}]})

    config = {}
    if system_prompt:
        config["system_instruction"] = system_prompt

    response = _gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=config if config else None,
    )
    return response.text


def _call_groq_multi(messages: list[dict], system_prompt: str = None) -> str:
    """Call Groq with multi-turn history."""
    groq_messages = []
    if system_prompt:
        groq_messages.append({"role": "system", "content": system_prompt})

    for msg in messages:
        groq_messages.append({
            "role": msg["role"],
            "content": msg["content"],
        })

    response = _groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=groq_messages,
        temperature=0.3,
        max_tokens=4096,
    )
    return response.choices[0].message.content
