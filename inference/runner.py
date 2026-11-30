"""Inferenza tramite Ollama (API locale) con chunking e determinismo."""
import os
import time
from pathlib import Path
from typing import List

import requests
import yaml

# URL del server Ollama (default locale)
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

# Percorso di default del file di configurazione dell'inferenza
DEFAULT_CONFIG_PATH = Path(
    os.environ.get("INFERENCE_CONFIG", "config/inference.yaml")
)


def load_config(path: Path) -> dict:
    """Carica la configurazione da un file YAML."""
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


_CFG = load_config(DEFAULT_CONFIG_PATH)
_DECODING = _CFG.get("decoding") or {}

# Ogni quanti chunk forzare lo scaricamento del runner per liberare VRAM/memoria
RESET_EVERY_N_CHUNKS = int(os.environ.get("OLLAMA_RESET_EVERY_N_CHUNKS", "0"))
# Breve pausa tra un chunk e l'altro (0.0 per evitare attese inutili)
PAUSE_BETWEEN_CHUNKS_SEC = float(os.environ.get("OLLAMA_CHUNK_PAUSE_SEC", "0.0"))
# >0 limita i retry; <=0 usa il tetto di sicurezza predefinito
MAX_RETRIES = int(os.environ.get("OLLAMA_MAX_RETRIES", "5"))
# Parametri di decodifica letti da inference.yaml con fallback sicuri
DEFAULT_NUM_CTX = int(_DECODING.get("num_ctx", 1024))
DEFAULT_TEMPERATURE = float(_DECODING.get("temperature", 0.0))
DEFAULT_NUM_GPU = int(
    os.environ.get("OLLAMA_NUM_GPU", _DECODING.get("num_gpu", -1))
)
DEFAULT_SEED = int(_DECODING.get("seed", 42))


def set_determinism(seed: int = 42):
    """Imposta i seed per Python (Ollama riceve il seed nelle opzioni di generazione)."""
    os.environ["PYTHONHASHSEED"] = str(seed)


def chunk_text(text: str, max_words: int = 140) -> List[str]:
    """Spezza il testo in blocchi da ~max_words parole rispettando i paragrafi."""
    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for para in text.split("\n"):
        words = para.split()
        if len(words) > max_words:
            if current:
                chunks.append("\n".join(current))
                current, current_words = [], 0
            for i in range(0, len(words), max_words):
                chunks.append(" ".join(words[i : i + max_words]))
        elif current_words + len(words) > max_words and current:
            chunks.append("\n".join(current))
            current = [para]
            current_words = len(words)
        else:
            current.append(para)
            current_words += len(words)

    if current:
        chunks.append("\n".join(current))

    return chunks


def _format_prompt(prompt: str) -> str:
    """Ollama accetta il prompt direttamente (gestisce il template del modello)."""
    return prompt


def _force_unload_model(model: str) -> None:
    """Chiede a Ollama di scaricare subito il modello dalla VRAM per resettare il runner."""
    try:
        requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": model, "prompt": "", "stream": False, "keep_alive": 0},
            timeout=30,
        )
    except requests.exceptions.RequestException:
        pass


def _format_http_error(exc: requests.exceptions.HTTPError) -> str:
    """Estrae status code e corpo della risposta per diagnosticare errori lato server."""
    if exc.response is None:
        return str(exc)
    body = (exc.response.text or "").strip()
    if len(body) > 300:
        body = body[:300] + "..."
    return f"HTTP {exc.response.status_code}" + (f" ({body})" if body else "")


def generate_ollama(
    model: str,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = DEFAULT_TEMPERATURE,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_gpu: int = DEFAULT_NUM_GPU,
    seed: int = DEFAULT_SEED,
    keep_alive: str | int = "60m",
    max_retries: int = MAX_RETRIES,
    verbose: bool = False,
) -> str:
    """Chiama l'API /api/generate di Ollama mantenendo fisso il num_ctx ricevuto."""
    attempt = 0

    while True:
        attempt += 1
        effective_max_tokens = (
            max_new_tokens if attempt == 1 else max(64, max_new_tokens // 2)
        )

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": effective_max_tokens,
                "num_ctx": num_ctx,
                "num_gpu": num_gpu,
                "seed": seed,
            },
            "keep_alive": keep_alive,
        }

        try:
            resp = requests.post(
                f"{OLLAMA_URL}/api/generate", json=payload, timeout=300
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "").strip()
        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            can_retry = (max_retries <= 0) or (attempt <= max_retries)
            if status in (429, 500, 502, 503, 504) and can_retry:
                wait_sec = min(60, 5 * attempt)
                if verbose:
                    print(
                        f"    [RETRY] {_format_http_error(e)} | tentativo {attempt}"
                        + (f"/{max_retries}" if max_retries > 0 else "")
                        + f" | num_ctx={num_ctx}, max_tokens={effective_max_tokens} | attendo {wait_sec}s",
                        flush=True,
                    )
                _force_unload_model(model)
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"Errore nella chiamata a Ollama: {_format_http_error(e)}") from e
        except requests.exceptions.RequestException as e:
            can_retry = (max_retries <= 0) or (attempt <= max_retries)
            if can_retry:
                wait_sec = min(60, 5 * attempt)
                if verbose:
                    print(
                        f"    [RETRY] Errore di rete/timeout ({e}) | tentativo {attempt}"
                        + (f"/{max_retries}" if max_retries > 0 else "")
                        + f" | num_ctx={num_ctx}, max_tokens={effective_max_tokens} | attendo {wait_sec}s",
                        flush=True,
                    )
                _force_unload_model(model)
                time.sleep(wait_sec)
                continue
            raise RuntimeError(f"Errore nella chiamata a Ollama: {e}") from e


def generate_chunked_ollama(
    model: str,
    strategy: str,
    skeleton: str,
    build_prompt_fn,
    ratio: float = 0.30,
    max_words_per_chunk: int = 140,
    temperature: float = DEFAULT_TEMPERATURE,
    num_ctx: int = DEFAULT_NUM_CTX,
    num_gpu: int = DEFAULT_NUM_GPU,
    seed: int = DEFAULT_SEED,
    max_new_tokens_cap: int = 384,
    verbose: bool = True,
) -> str:
    """Inferenza blocco per blocco usando Ollama."""
    chunks = chunk_text(skeleton, max_words=max_words_per_chunk)
    parts: List[str] = []
    total = len(chunks)

    for idx, chunk in enumerate(chunks, start=1):
        if not chunk.strip():
            parts.append(chunk)
            continue

        prompt = build_prompt_fn(strategy, chunk)
        chunk_toks = len(chunk.split())
        expected = int(chunk_toks / max(0.45, 1.0 - ratio) * 1.15) + 24
        max_new = max(64, min(max_new_tokens_cap, expected))

        should_unload = (
            RESET_EVERY_N_CHUNKS > 0
            and idx < total
            and (idx % RESET_EVERY_N_CHUNKS == 0)
        )
        keep_alive: str | int = 0 if should_unload else "60m"

        out = generate_ollama(
            model=model,
            prompt=prompt,
            max_new_tokens=max_new,
            temperature=temperature,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            seed=seed,
            keep_alive=keep_alive,
            verbose=verbose,
        )
        parts.append(out)

        if should_unload:
            time.sleep(1.5)
        elif PAUSE_BETWEEN_CHUNKS_SEC > 0 and idx < total:
            time.sleep(PAUSE_BETWEEN_CHUNKS_SEC)

        if verbose and (idx % 10 == 0 or idx == total):
            print(f"    chunk {idx}/{total}", flush=True)

    return "\n".join(parts)
