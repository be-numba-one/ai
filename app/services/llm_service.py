"""Client OpenAI-compatible untuk generasi jawaban (GPT Luna 6 via zroute)."""

import json
import os
import urllib.request

DEFAULT_BASE_URL = "https://zroute.zuxler.my.id/v1"
DEFAULT_MODEL = "cx/gpt-6-luna"


def generate(system_instruction: str, user_content: str, temperature: float = 0.2, timeout: int = 60) -> str:
    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "")
    model = os.getenv("LLM_MODEL", DEFAULT_MODEL)
    if not api_key:
        raise RuntimeError("LLM_API_KEY belum dikonfigurasi")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
    }
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "cinta-laundry-ai/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("LLM tidak mengembalikan pilihan jawaban")
    return (choices[0].get("message", {}).get("content") or "").strip()
