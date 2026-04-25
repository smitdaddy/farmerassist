import pytest

from services.translation import TranslationService


@pytest.fixture()
def translation_service(monkeypatch):
    # ensure google client is not initialized
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    return TranslationService()


def test_translate_to_english_fallback(translation_service):
    result = translation_service.translate_to_english("Namaste")
    assert result.text == "Namaste"
    assert result.source_lang in {"hi", "en"}
    assert result.was_translated is False
    assert result.provider == "fallback"


def test_translate_from_english_passthrough(translation_service):
    result = translation_service.translate_from_english("Hello", "en")
    assert result.text == "Hello"
    assert result.was_translated is False
    assert result.target_lang == "en"
