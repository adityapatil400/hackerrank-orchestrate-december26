"""Reusable Google Gemini client wrapper using the official google-genai SDK."""

from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Protocol, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import httpx
from pydantic import BaseModel, Field, ValidationError

T = TypeVar("T", bound=BaseModel)

_CODE_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_DIR.parent


class GeminiClientError(RuntimeError):
    """Base error raised for unrecoverable Gemini client failures."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when Gemini API credentials or SDK configuration are missing/invalid."""


class GeminiTransientError(GeminiClientError):
    """Raised when retries exhaust after transient API, rate-limit, or timeout errors."""


class GeminiMalformedResponseError(GeminiClientError):
    """Raised when Gemini output cannot be parsed or validated against the schema."""


class GeminiConfig(BaseModel):
    """Configuration for Gemini API calls with safe deterministic defaults."""

    reasoning_model: str = Field(default="gemini-2.5-flash", min_length=1)
    vision_model: str = Field(default="gemini-2.5-flash", min_length=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    backoff_base_seconds: float = Field(default=0.5, ge=0.0, le=30.0)
    max_backoff_seconds: float = Field(default=8.0, ge=0.0, le=60.0)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, gt=0, le=65536)
    max_inline_media_bytes: int = Field(default=20 * 1024 * 1024, gt=0)


class GeminiUsageRecord(BaseModel):
    """Telemetry captured per Gemini request for evaluation/usage_report.md."""

    operation: str
    model_name: str
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0
    attempts: int = 1
    latency_ms: float = 0.0
    cache_hit: bool = False
    succeeded: bool = True
    error_message: str | None = None


class RawGenAIClientProtocol(Protocol):
    """Minimal protocol satisfied by google.genai.Client and mock test doubles."""

    @property
    def models(self) -> Any: ...


def load_gemini_api_key(env_file: str | Path | None = None) -> str | None:
    """Safely load GEMINI_API_KEY (or GOOGLE_API_KEY) from .env and process env."""
    candidate_paths: list[Path] = []
    if env_file is not None:
        candidate_paths.append(Path(env_file))
    else:
        candidate_paths.extend([_REPO_ROOT / ".env", _CODE_DIR / ".env"])

    for path in candidate_paths:
        if path.is_file():
            load_dotenv(dotenv_path=path, override=False)

    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    return api_key or None


def detect_media_mime_type(path: Path) -> str:
    """Resolve MIME type for campaign creative images and videos."""
    suffix = path.suffix.lower()
    mapping = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
    }
    if suffix not in mapping:
        raise GeminiClientError(f"Unsupported creative media extension '{suffix}' for {path.name}")
    return mapping[suffix]


class GeminiClient:
    """Reusable Google Gemini SDK client with retries, timeouts, telemetry, and schema validation."""

    _RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
    _NON_RETRYABLE_STATUS_CODES = {400, 401, 403, 404}

    def __init__(
        self,
        *,
        config: GeminiConfig | None = None,
        api_key: str | None = None,
        env_file: str | Path | None = None,
        sdk_client: RawGenAIClientProtocol | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self.config = config or GeminiConfig()
        self._explicit_api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self._env_file = env_file
        self._sdk_client = sdk_client
        self._sleep_fn = sleep_fn or time.sleep
        self.usage_records: list[GeminiUsageRecord] = []

    @property
    def is_configured(self) -> bool:
        """Return True if an SDK client was injected or an API key can be resolved."""
        if self._sdk_client is not None or self._explicit_api_key:
            return True
        return load_gemini_api_key(self._env_file) is not None

    def _get_sdk_client(self) -> RawGenAIClientProtocol:
        if self._sdk_client is not None:
            return self._sdk_client
        key = self._explicit_api_key or load_gemini_api_key(self._env_file)
        if not key:
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or environment variables."
            )
        timeout_ms = max(1000, int(self.config.timeout_seconds * 1000))
        http_opts = genai_types.HttpOptions(timeout=timeout_ms)
        self._sdk_client = genai.Client(api_key=key, http_options=http_opts)
        return self._sdk_client

    def _compute_backoff(self, attempt_index: int) -> float:
        if self.config.backoff_base_seconds <= 0:
            return 0.0
        exp = self.config.backoff_base_seconds * (2 ** attempt_index)
        capped = min(exp, self.config.max_backoff_seconds)
        jitter = random.uniform(0.0, capped * 0.2)
        return float(capped + jitter)

    @classmethod
    def _classify_api_error(cls, exc: Exception) -> tuple[bool, str]:
        """Return (is_retryable, sanitized_message) without exposing secrets."""
        if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
            return True, f"Request timed out: {exc}"
        if isinstance(exc, genai_errors.APIError):
            code = getattr(exc, "code", None)
            status = getattr(exc, "status", None)
            msg = str(getattr(exc, "message", None) or exc)
            if code in cls._NON_RETRYABLE_STATUS_CODES:
                return False, f"Gemini API error ({code or status}): {msg}"
            if code in cls._RETRYABLE_STATUS_CODES or "rate" in msg.lower() or "timeout" in msg.lower():
                return True, f"Retryable Gemini API error ({code or status}): {msg}"
            return False, f"Gemini API error ({code or status}): {msg}"
        if isinstance(exc, (ConnectionError, OSError, httpx.TransportError)):
            return True, f"Network/transport error: {exc}"
        return False, f"Unexpected Gemini error ({type(exc).__name__}): {exc}"

    @staticmethod
    def _extract_response_text(response: Any) -> str:
        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, BaseModel):
            return parsed.model_dump_json()
        if isinstance(parsed, dict):
            return json.dumps(parsed)
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        candidates = getattr(response, "candidates", None) or []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                ptext = getattr(part, "text", None)
                if isinstance(ptext, str) and ptext.strip():
                    return ptext.strip()
        raise GeminiMalformedResponseError("Gemini returned an empty response payload.")

    @staticmethod
    def _extract_token_counts(response: Any) -> tuple[int, int, int]:
        meta = getattr(response, "usage_metadata", None)
        if meta is None:
            return 0, 0, 0
        prompt_t = int(getattr(meta, "prompt_token_count", 0) or 0)
        cand_t = int(getattr(meta, "candidates_token_count", 0) or 0)
        total_t = int(getattr(meta, "total_token_count", 0) or (prompt_t + cand_t))
        return prompt_t, cand_t, total_t

    @staticmethod
    def _strip_markdown_fences(raw: str) -> str:
        text = raw.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 2 and lines[0].startswith("```"):
                lines = lines[1:]
                if lines and lines[-1].strip() == "```":
                    lines = lines[:-1]
                return "\n".join(lines).strip()
        return text

    def generate_structured(
        self,
        *,
        prompt: str,
        response_model: type[T],
        system_instruction: str | None = None,
        model_name: str | None = None,
        operation: str = "structured_reasoning",
    ) -> T:
        """Run a text-only structured JSON Gemini request validated via Pydantic."""
        return self.generate_multimodal_structured(
            prompt=prompt,
            media_paths=[],
            response_model=response_model,
            system_instruction=system_instruction,
            model_name=model_name or self.config.reasoning_model,
            operation=operation,
        )

    def generate_multimodal_structured(
        self,
        *,
        prompt: str,
        media_paths: list[Path],
        response_model: type[T],
        system_instruction: str | None = None,
        model_name: str | None = None,
        operation: str = "multimodal_reasoning",
    ) -> T:
        """Run a multimodal (text + image/video) structured Gemini request with retries."""
        client = self._get_sdk_client()
        chosen_model = model_name or self.config.vision_model
        contents: list[Any] = [prompt]

        for mpath in media_paths:
            if not mpath.is_file():
                raise GeminiClientError(f"Creative media file not found: {mpath}")
            size = mpath.stat().st_size
            if size == 0:
                raise GeminiClientError(f"Creative media file is empty: {mpath}")
            if size > self.config.max_inline_media_bytes:
                raise GeminiClientError(
                    f"Creative media file {mpath.name} ({size} bytes) exceeds inline limit "
                    f"({self.config.max_inline_media_bytes} bytes)."
                )
            mime_type = detect_media_mime_type(mpath)
            contents.append(genai_types.Part.from_bytes(data=mpath.read_bytes(), mime_type=mime_type))

        gen_config = genai_types.GenerateContentConfig(
            temperature=self.config.temperature,
            max_output_tokens=self.config.max_output_tokens,
            response_mime_type="application/json",
            response_schema=response_model,
            system_instruction=system_instruction,
        )

        total_attempts = 1 + self.config.max_retries
        start = time.monotonic()
        last_error: Exception | None = None

        for attempt in range(total_attempts):
            try:
                response = client.models.generate_content(
                    model=chosen_model,
                    contents=contents,
                    config=gen_config,
                )
                raw_text = self._extract_response_text(response)
                cleaned = self._strip_markdown_fences(raw_text)
                validated = response_model.model_validate_json(cleaned)
                prompt_t, cand_t, total_t = self._extract_token_counts(response)
                self.usage_records.append(
                    GeminiUsageRecord(
                        operation=operation,
                        model_name=chosen_model,
                        prompt_tokens=prompt_t,
                        candidate_tokens=cand_t,
                        total_tokens=total_t,
                        attempts=attempt + 1,
                        latency_ms=round((time.monotonic() - start) * 1000.0, 2),
                        succeeded=True,
                    )
                )
                return validated
            except (ValidationError, json.JSONDecodeError, GeminiMalformedResponseError) as exc:
                last_error = GeminiMalformedResponseError(
                    f"Malformed or schema-invalid Gemini response: {exc}"
                )
                if attempt + 1 < total_attempts:
                    self._sleep_fn(self._compute_backoff(attempt))
                    continue
            except GeminiConfigurationError:
                raise
            except Exception as exc:
                retryable, msg = self._classify_api_error(exc)
                last_error = (
                    GeminiTransientError(msg) if retryable else GeminiClientError(msg)
                )
                if retryable and attempt + 1 < total_attempts:
                    self._sleep_fn(self._compute_backoff(attempt))
                    continue
                if not retryable:
                    self.usage_records.append(
                        GeminiUsageRecord(
                            operation=operation,
                            model_name=chosen_model,
                            attempts=attempt + 1,
                            latency_ms=round((time.monotonic() - start) * 1000.0, 2),
                            succeeded=False,
                            error_message=msg,
                        )
                    )
                    raise last_error from exc

        err_msg = str(last_error) if last_error is not None else "Gemini request failed after retries."
        self.usage_records.append(
            GeminiUsageRecord(
                operation=operation,
                model_name=chosen_model,
                attempts=total_attempts,
                latency_ms=round((time.monotonic() - start) * 1000.0, 2),
                succeeded=False,
                error_message=err_msg,
            )
        )
        if last_error is not None:
            raise last_error
        raise GeminiTransientError(err_msg)
