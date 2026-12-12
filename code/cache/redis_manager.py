"""Optional Redis connection, health check, and JSON serialization manager."""

from __future__ import annotations

import json
import os
from typing import Any, TypeVar

from pydantic import BaseModel, Field, ValidationError
from redis import Redis
from redis.exceptions import RedisError

T = TypeVar("T", bound=BaseModel)
MAX_TTL_SECONDS = 604800  # 7 days upper bound so no entry is effectively permanent.


def _reject_non_finite_json(constant: str) -> Any:
    raise ValueError(f"Non-finite JSON constant rejected: {constant}")


class RedisConfig(BaseModel):
    """Configuration for optional Redis caching with bounded TTLs."""

    url: str | None = Field(default_factory=lambda: os.getenv("REDIS_URL"))
    host: str = Field(default_factory=lambda: os.getenv("REDIS_HOST", "localhost"))
    port: int = Field(default_factory=lambda: int(os.getenv("REDIS_PORT", "6379")))
    db: int = Field(default_factory=lambda: int(os.getenv("REDIS_DB", "0")))
    password: str | None = Field(default_factory=lambda: os.getenv("REDIS_PASSWORD"))
    socket_timeout_sec: float = Field(default=1.5, gt=0.0)
    default_ttl_seconds: int = Field(default=3600, gt=0, le=MAX_TTL_SECONDS)
    enabled: bool = Field(default=True)


class RedisManager:
    """Manages optional Redis connections with validated JSON serialization and safe fallback."""

    def __init__(
        self,
        config: RedisConfig | None = None,
        client: Any | None = None,
    ) -> None:
        self.config = config or RedisConfig()
        self._client = client

    def _get_client(self) -> Any | None:
        if not self.config.enabled:
            return None
        if self._client is not None:
            return self._client
        try:
            if self.config.url:
                self._client = Redis.from_url(
                    self.config.url,
                    decode_responses=True,
                    socket_timeout=self.config.socket_timeout_sec,
                    socket_connect_timeout=self.config.socket_timeout_sec,
                )
            else:
                self._client = Redis(
                    host=self.config.host,
                    port=self.config.port,
                    db=self.config.db,
                    password=self.config.password,
                    decode_responses=True,
                    socket_timeout=self.config.socket_timeout_sec,
                    socket_connect_timeout=self.config.socket_timeout_sec,
                )
            return self._client
        except (RedisError, OSError, ValueError):
            return None

    def health_check(self) -> bool:
        """Ping Redis safely; returns False when disabled or unavailable."""
        client = self._get_client()
        if client is None:
            return False
        try:
            return bool(client.ping())
        except (RedisError, OSError, TimeoutError):
            return False

    def get_raw(self, key: str) -> str | None:
        """Fetch raw string from Redis; returns None on miss or connection failure."""
        client = self._get_client()
        if client is None or not key:
            return None
        try:
            val = client.get(key)
            if val is None:
                return None
            return val.decode("utf-8") if isinstance(val, bytes) else str(val)
        except (RedisError, OSError, TimeoutError, UnicodeDecodeError):
            return None

    def get_json(self, key: str, model_cls: type[T] | None = None) -> T | Any | None:
        """Fetch and validate JSON (or Pydantic model) from Redis; returns None on error/invalid data."""
        raw = self.get_raw(key)
        if raw is None:
            return None
        try:
            decoded = json.loads(raw, parse_constant=_reject_non_finite_json)
        except (json.JSONDecodeError, ValueError):
            return None

        if model_cls is not None:
            try:
                return model_cls.model_validate(decoded)
            except ValidationError:
                return None
        return decoded

    def set_json(
        self,
        key: str,
        value: BaseModel | dict[str, Any] | list[Any],
        ttl_seconds: int | None = None,
    ) -> bool:
        """Serialize value to JSON and store with an explicit positive TTL."""
        client = self._get_client()
        if client is None or not key or value is None:
            return False

        ttl = ttl_seconds if ttl_seconds is not None else self.config.default_ttl_seconds
        if ttl <= 0 or ttl > MAX_TTL_SECONDS:
            raise ValueError(
                f"ttl_seconds must be positive and <= {MAX_TTL_SECONDS}; permanent caching is disallowed."
            )

        payload_obj = value.model_dump(mode="json") if isinstance(value, BaseModel) else value
        try:
            encoded = json.dumps(
                payload_obj,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            return bool(client.set(key, encoded, ex=int(ttl)))
        except (RedisError, OSError, TimeoutError, TypeError, ValueError):
            return False

    def delete(self, key: str) -> bool:
        """Delete a key safely."""
        client = self._get_client()
        if client is None or not key:
            return False
        try:
            return bool(client.delete(key))
        except (RedisError, OSError, TimeoutError):
            return False

    def ttl(self, key: str) -> int | None:
        """Inspect remaining TTL in seconds for a key, or None if unavailable."""
        client = self._get_client()
        if client is None or not key:
            return None
        try:
            val = int(client.ttl(key))
            return val if val >= 0 else None
        except (RedisError, OSError, TimeoutError, ValueError):
            return None
