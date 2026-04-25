"""Translation helpers for the Agri-Assistant project.

The service prefers Google Cloud Translate when credentials are available,
but gracefully falls back to lightweight language detection plus no-op
translations so that the rest of the stack can keep working during local
development.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

from langdetect import DetectorFactory, LangDetectException, detect

try:  # pragma: no cover - optional dependency at runtime
    from google.cloud import translate_v2 as translate  # type: ignore
except Exception:  # pragma: no cover - intentionally broad to swallow SDK import errors
    translate = None  # type: ignore


DetectorFactory.seed = 42  # make detection deterministic across runs


LOGGER = logging.getLogger(__name__)


@dataclass
class TranslationResult:
    """Normalized output for translations."""

    text: str
    source_lang: str
    target_lang: str
    was_translated: bool
    provider: str


class TranslationService:
    """Thin wrapper around Google Translate with sensible fallbacks."""

    def __init__(
        self,
        target_language: str = "en",
        project_id: Optional[str] = None,
        credentials_path: Optional[str] = None,
        location: str = "global",
    ) -> None:
        self.default_target_language = target_language
        self.project_id = project_id or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = location
        self.credentials_path = credentials_path or os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        self._client = self._maybe_build_client()

    def _maybe_build_client(self):  # pragma: no cover - exercised indirectly
        if translate is None:
            LOGGER.info("google-cloud-translate SDK not available; using fallback translator")
            return None
        if not (self.project_id or self.credentials_path or os.getenv("GOOGLE_API_KEY")):
            LOGGER.info("Google translate credentials not configured; using fallback translator")
            return None
        try:
            return translate.Client()
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.warning("Failed to initialize Google Translate client: %s", exc)
            return None

    def detect_language(self, text: str) -> str:
        """Best-effort language detection."""

        stripped = text.strip()
        if not stripped:
            return self.default_target_language
        if self._client is not None:
            try:
                detection = self._client.detect_language(stripped)
                if isinstance(detection, list):  # google SDK may return list
                    detection = detection[0]
                code = detection.get("language")
                if code:
                    return code
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.debug("Google detection failed, falling back to langdetect: %s", exc)
        try:
            return detect(stripped)
        except LangDetectException:
            return self.default_target_language

    def translate_to_english(self, text: str) -> TranslationResult:
        source_lang = self.detect_language(text)
        if source_lang == "en":
            return TranslationResult(
                text=text,
                source_lang=source_lang,
                target_lang="en",
                was_translated=False,
                provider="fallback" if self._client is None else "google",
            )
        result = self._translate(text, source_lang=source_lang, target_lang="en")
        return result

    def translate_from_english(self, text: str, target_lang: str) -> TranslationResult:
        if not target_lang or target_lang == "en":
            return TranslationResult(
                text=text,
                source_lang="en",
                target_lang="en",
                was_translated=False,
                provider="fallback" if self._client is None else "google",
            )
        return self._translate(text, source_lang="en", target_lang=target_lang)

    def _translate(self, text: str, source_lang: str, target_lang: str) -> TranslationResult:
        cleaned = text.strip()
        if not cleaned:
            return TranslationResult(
                text="",
                source_lang=source_lang,
                target_lang=target_lang,
                was_translated=False,
                provider="fallback" if self._client is None else "google",
            )
        if self._client is None:
            if source_lang == target_lang:
                return TranslationResult(cleaned, source_lang, target_lang, False, "fallback")
            LOGGER.warning(
                "Translation requested from %s to %s but Google SDK not configured; returning source text",
                source_lang,
                target_lang,
            )
            return TranslationResult(cleaned, source_lang, target_lang, False, "fallback")
        try:
            translated = self._client.translate(cleaned, source_language=source_lang, target_language=target_lang)
            return TranslationResult(
                text=translated.get("translatedText", cleaned),
                source_lang=source_lang,
                target_lang=target_lang,
                was_translated=True,
                provider="google",
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            LOGGER.error("Google translation failed (%s); returning original text", exc)
            return TranslationResult(cleaned, source_lang, target_lang, False, "fallback")


@lru_cache(maxsize=1)
def get_translation_service() -> TranslationService:
    """Cache a default instance for reuse inside Streamlit."""

    return TranslationService()
