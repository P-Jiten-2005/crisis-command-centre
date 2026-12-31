"""Safety checks: tests must never use the real API key or the real database."""

import re

import pytest
from dotenv import dotenv_values

from agents.base import build_llm
from config import PROJECT_ROOT, ConfigurationError, Settings, get_settings
from db.database import get_database

ENV_EXAMPLE = PROJECT_ROOT / ".env.example"


# These compare to a bool first, so a failure never prints a real secret.
def test_groq_key_is_blank():
    is_blank = get_settings().groq_api_key.get_secret_value() == ""
    assert is_blank


def test_database_url_is_in_memory():
    settings_are_safe = get_settings().database_url == "sqlite://"
    engine_is_safe = str(get_database().engine.url) == "sqlite://"
    assert settings_are_safe
    assert engine_is_safe


def test_knowledge_base_folder_is_outside_the_project():
    assert not get_settings().chroma_persist_dir.is_relative_to(PROJECT_ROOT)


def test_real_llm_cannot_be_built():
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        build_llm(get_settings())


def test_env_example_has_no_secrets():
    values = dotenv_values(ENV_EXAMPLE)
    assert values["GROQ_API_KEY"] == ""
    assert values["POSTGRES_PASSWORD"] == ""


def test_env_example_lists_every_setting():
    used = set(re.findall(r'(?:getenv|_env_bool)\("([A-Z_]+)"', (PROJECT_ROOT / "config.py").read_text("utf-8")))
    listed = set(re.findall(r"^(?:# )?([A-Z_]+)=", ENV_EXAMPLE.read_text("utf-8"), re.MULTILINE))
    assert used, "no settings found in config.py"
    assert used - listed == set()


def test_env_example_loads(monkeypatch):
    for name, value in dotenv_values(ENV_EXAMPLE).items():
        monkeypatch.setenv(name, value)
    assert Settings.from_env().groq_model == "openai/gpt-oss-120b"
