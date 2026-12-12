"""Scrub common connection secrets and inline media before saving or analyzing DSPy captures.

This is not a general PII filter. Prompts, tool results and errors remain sensitive.
"""

from __future__ import annotations

import os
import re
from typing import Any

_REDACTED = "[redacted]"
_MEDIA = "[media omitted]"
_SECRET_NAME = (
    r"(?:api[_-]?key|authorization|password|secret|access[_-]?token|refresh[_-]?token|auth[_-]?token|token|cookie)"
)
_SECRET = re.compile(rf"(?:^|[_-]){_SECRET_NAME}$", re.IGNORECASE)
_INLINE_SECRET = re.compile(
    rf"""(?i)(?:\b{_SECRET_NAME}[\"']?\s*[:=]\s*[\"']?(?:(?:bearer|basic)\s+)?|\bbearer\s+)[^\s'\",;}}&]+|\bsk-[a-zA-Z0-9_-]{{16,}}"""
)
_DATA = re.compile(
    r"data:(?:[\w.+-]+/[\w.+-]+(?:;[\w.+-]+(?:=[\w.-]+)?)*|;base64),[^\s'\"<>]*|[A-Za-z0-9+/]{1024,}={0,2}",
    re.IGNORECASE,
)


def sanitize(value: Any, *, secrets=()) -> Any:
    """Redact structured fields and repeated occurrences in rendered prompts and exceptions."""
    secrets = {s for s in secrets if isinstance(s, str) and s}
    secrets.update(v for k, v in os.environ.items() if _SECRET.search(k) and len(v) >= 8)

    def collect(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if _SECRET.search(k) and isinstance(v, str) and len(v) >= 8:
                    secrets.add(v)
                    if v.lower().startswith("bearer ") and len(v) >= 15:
                        secrets.add(v[7:])
                collect(v)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)

    def clean(obj):
        if isinstance(obj, str):
            obj = _DATA.sub(_MEDIA, obj)
            for secret in ordered:
                obj = obj.replace(secret, _REDACTED)
            return _INLINE_SECRET.sub(_REDACTED, obj)
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, dict):
            media = obj.get("type") in ("image", "image_url", "audio", "input_audio", "file", "video", "base64")
            result = {}
            for k, v in obj.items():
                if _SECRET.search(k):
                    result[clean(k)] = _REDACTED
                elif media and k in ("data", "source", "image_url", "input_audio", "base64", "file_data"):
                    result[clean(k)] = _MEDIA
                else:
                    result[clean(k)] = clean(v)
            return result
        return obj

    collect(value)
    ordered = sorted(secrets, key=len, reverse=True)
    return clean(value)
