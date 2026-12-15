"""A key set in the platform gives real model answers with no code change (the provider libraries
ship in requirements.txt), and a failed model call is answered, not raised - before, a wrong key
turned every non-arithmetic message into a bare 500.

Also: the reply is the model's text only (a model that thinks first answers with a list of
blocks), and the default Anthropic model is a current one.

No network: the model client is swapped for one whose invoke() raises, the way a real
authentication error or timeout would, or answers with a fixed message."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import main

client = TestClient(main.app)


def _pins() -> set[str]:
    lines = Path(main.__file__).with_name("requirements.txt").read_text().splitlines()
    return {line.split("==")[0].lower() for line in lines if "==" in line and not line.startswith("#")}


def test_both_provider_libraries_ship_in_requirements_txt():
    # The platform installs requirements.txt only: without these, a key set in the platform got
    # "langchain-openai is not installed" instead of a model answer.
    assert {"langchain-openai", "langchain-anthropic"} <= _pins()


class AuthenticationError(Exception):
    """Stands in for the provider SDK's own error class: only its name reaches the reply."""


class _FailingModel:
    def invoke(self, message):
        raise AuthenticationError("Incorrect API key provided: sk-te****1234")


@pytest.mark.parametrize(
    ("provider", "key_var", "builder"),
    [("openai", "OPENAI_API_KEY", "_openai_model"), ("anthropic", "ANTHROPIC_API_KEY", "_anthropic_model")],
)
def test_a_failed_model_call_is_answered_with_mode_error(monkeypatch, provider, key_var, builder):
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv(key_var, "sk-wrong")
    monkeypatch.setattr(main, builder, lambda gateway_url: _FailingModel())

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "error"
    assert body["reply"] == main.MODEL_ERROR_MESSAGE.format(error="AuthenticationError")
    # The exception's own text (which can carry part of the key) never reaches the caller.
    assert "sk-" not in body["reply"]


def test_arithmetic_still_needs_no_model_even_with_a_failing_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-wrong")
    monkeypatch.setattr(main, "_openai_model", lambda gateway_url: _FailingModel())
    assert client.post("/chat", json={"message": "what is 2+3*4?"}).json() == {
        "message": "what is 2+3*4?",
        "reply": "2+3*4 = 14",
        "mode": "tool",
    }


class _ThinkingModel:
    """Answers the way a model that thinks first does: a thinking block, then the text."""

    def invoke(self, message):
        from langchain_core.messages import AIMessage

        return AIMessage(
            content=[
                {"type": "thinking", "thinking": "", "signature": "c2ln"},
                {"type": "text", "text": "Hello! I'm a LangGraph starter agent."},
            ]
        )


def test_a_thinking_models_reply_is_only_its_text(monkeypatch):
    # str(reply.content) printed the whole block list, thinking block included.
    monkeypatch.delenv("AGENTGATEWAY_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr(main, "_anthropic_model", lambda gateway_url: _ThinkingModel())

    body = client.post("/chat", json={"message": "who are you?"}).json()

    assert body == {"message": "who are you?", "reply": "Hello! I'm a LangGraph starter agent.", "mode": "model"}


def test_the_default_anthropic_model_is_a_current_one(monkeypatch):
    # claude-3-5-haiku-latest, the old default, was retired on 2026-02-19: every call with an
    # Anthropic key and no MODEL_NAME failed with "model not found".
    monkeypatch.delenv("MODEL_NAME", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    model = main._anthropic_model(None)
    assert model.model == main.DEFAULT_ANTHROPIC_MODEL == "claude-haiku-5-5"
    assert model.max_tokens == main.ANTHROPIC_MAX_TOKENS
