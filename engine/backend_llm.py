"""
engine/backend_llm.py
=====================
Ollama LLM backend supporting single-chunk translation and Macro-Batch Polishing
with custom Glossary injection and automatic draft fallback.
"""

import time
from collections.abc import Callable

import requests

from engine.core import build_prompts, clean_llm_response, verify_placeholders


class LLMBackend:
    """
    Handles Ollama inference, single-prompt isomorphic retries,
    and multi-line Macro Polishing with Glossary enforcement.
    """

    name: str = "llm"

    def __init__(
        self,
        model_name: str = "gemma4:e2b-it-qat",
        ollama_url: str = "http://localhost:11434",
        context_window: int = 4096,
    ):
        self.model_name = model_name
        self.ollama_url = ollama_url.rstrip("/")
        self.generate_url = f"{self.ollama_url}/api/generate"
        self.context_window = context_window
        self.last_meta: dict = {}
        self.last_error: str | None = None

    def is_available(self) -> bool:
        """Returns True if Ollama service is reachable."""
        try:
            r = requests.get(f"{self.ollama_url}/api/tags", timeout=2.0)
            return r.status_code == 200
        except Exception:
            return False

    def is_ready(self, direction: str) -> bool:
        """Returns True if Ollama is reachable and ready for translation."""
        return self.is_available()

    def is_model_loaded(self) -> bool:
        """Returns True if this model is currently resident in VRAM/RAM."""
        try:
            r = requests.get(f"{self.ollama_url}/api/ps", timeout=2.0)
            if r.status_code == 200:
                for m in r.json().get("models", []):
                    m_name = m.get("name") or m.get("model") or ""
                    if self.model_name in m_name or m_name in self.model_name:
                        return True
        except Exception:
            pass
        return False

    def unload(self) -> bool:
        """Evicts this model immediately from memory to free system RAM/VRAM."""
        try:
            payload = {"model": self.model_name, "prompt": "", "keep_alive": 0}
            r = requests.post(self.generate_url, json=payload, timeout=5.0)
            return r.status_code == 200
        except Exception:
            return False

    def translate(
        self,
        text: str,
        direction: str,
        placeholder_map: dict[str, str] | None = None,
        context: str | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> tuple[str | None, float]:
        """
        Unified TranslationBackend protocol method.
        Executes standard 2-attempt translation with isomorphic few-shot fallback.
        """
        return self.translate_single(
            masked_text=text,
            number_map=placeholder_map or {},
            direction=direction,
            context=context,
            log_cb=log_cb,
        )

    def translate_single(
        self,
        masked_text: str,
        number_map: dict[str, str],
        direction: str,
        context: str | None = None,
        log_cb: Callable[[str], None] | None = None,
    ) -> tuple[str | None, float]:
        """
        Executes standard 2-attempt translation with isomorphic few-shot fallback.
        Detects length truncation (`done_reason == 'length'`), unclosed `<think>`
        blocks, HTTP errors, and timeouts without swallowing exceptions silently.
        Returns: (translated_masked_text, elapsed_seconds)
        """
        self.last_meta = {}
        self.last_error = None
        prompt_1, prompt_2 = build_prompts(direction, masked_text, number_map, context)
        send_think_false = True

        for attempt_idx, (prompt, temp) in enumerate(((prompt_1, 0.1), (prompt_2, 0.0)), start=1):
            t0 = time.time()
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "10m",
                "options": {"num_ctx": self.context_window, "temperature": temp},
            }
            if send_think_false:
                payload["think"] = False
            try:
                res = requests.post(self.generate_url, json=payload, timeout=120)
                if res.status_code == 400 and send_think_false and "think" in res.text.lower():
                    send_think_false = False
                    payload.pop("think", None)
                    res = requests.post(self.generate_url, json=payload, timeout=120)
                elapsed = time.time() - t0
                if res.status_code != 200:
                    self.last_error = f"HTTP {res.status_code} on attempt {attempt_idx}"
                    self.last_meta["error_code"] = "BACKEND_HTTP_ERROR"
                    continue
                body = res.json()
                done_reason = str(body.get("done_reason") or "").lower()
                if done_reason == "length":
                    self.last_meta["output_truncated"] = True
                    self.last_error = "Output truncated (done_reason=length)"
                    continue
                raw_res = str(body.get("response", "")).strip()
                result = clean_llm_response(raw_res)
                if not result and "<think" in raw_res.lower():
                    self.last_meta["malformed_think"] = True
                    self.last_error = "Unclosed <think> tag in model response"
                    continue
                if verify_placeholders(result, number_map, masked_text):
                    self.last_meta = {"output_truncated": False, "attempt": attempt_idx}
                    self.last_error = None
                    return result, elapsed
                self.last_error = f"Placeholder check failed on attempt {attempt_idx}"
                self.last_meta["placeholder_mismatch"] = True
            except Exception as exc:
                err_name = type(exc).__name__
                self.last_error = f"{err_name}: {exc}"
                self.last_meta["error_code"] = (
                    "BACKEND_TIMEOUT"
                    if "timeout" in err_name.lower() or "timeout" in str(exc).lower()
                    else "BACKEND_ERROR"
                )
                if log_cb:
                    log_cb(f"  [!] LLM attempt {attempt_idx} error: {self.last_error}")

        return None, 0.0
