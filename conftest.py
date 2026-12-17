"""Общие настройки тестов."""
import pytest


@pytest.fixture(autouse=True)
def _no_real_gigachat(monkeypatch):
    """Тесты не должны ходить в GigaChat, даже если ключ задан в окружении. Нужный тест задаёт его сам."""
    monkeypatch.delenv("GIGACHAT_CREDENTIALS", raising=False)
