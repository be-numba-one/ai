"""Client embedding OpenAI-compatible (BGE-M3 via api.amanai.sh)."""

import json
import os
import urllib.request

DEFAULT_BASE_URL = "https://api.amanai.sh/v1"
DEFAULT_MODEL = "bge-m3"


def embed_texts(texts: list[str], timeout: int = 60) -> list[list[float]]:
    base_url = os.getenv("EMBEDDING_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    api_key = os.getenv("EMBEDDING_API_KEY", "")
    model = os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
    if not api_key:
        raise RuntimeError("EMBEDDING_API_KEY belum dikonfigurasi")

    request = urllib.request.Request(
        f"{base_url}/embeddings",
        data=json.dumps({"model": model, "input": texts}).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "cinta-laundry-ai/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode())

    items = sorted(body.get("data") or [], key=lambda item: item.get("index", 0))
    embeddings = [item["embedding"] for item in items]
    if len(embeddings) != len(texts):
        raise RuntimeError(f"Jumlah embedding tidak sesuai: {len(embeddings)} != {len(texts)}")
    return embeddings
