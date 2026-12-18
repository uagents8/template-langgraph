"""Mind's address (main._mind_url(), see tests/test_mind_fallback.py for when it is used) points
the real LangChain chat client at Mind instead of the provider's default base URL - checked here
at the construction layer (_openai_model/_anthropic_model), the same split _respond_with_openai/
_respond_with_anthropic use so a test can inspect the client without making a real network call
(ChatOpenAI/ChatAnthropic don't connect until invoke()).

langchain-openai/langchain-anthropic ship in requirements.txt (what the platform deploys), so a
key or a Mind connection gives real model answers with no code change - see README.md's "Use a
real model".

The gateway (agentgateway) normalizes every provider's response to the OpenAI ``choices`` shape,
so the Anthropic gateway path uses ChatOpenAI, not ChatAnthropic (#3666)."""

from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from main import _anthropic_model, _openai_model

GATEWAY_BASE_URL = "http://workspace-gateway.uagents-mcp-abc.svc.cluster.local:8080"


def test_openai_model_points_at_the_gateway_when_a_base_url_is_given():
    model = _openai_model(GATEWAY_BASE_URL)
    assert model.openai_api_base == f"{GATEWAY_BASE_URL}/providers/openai"
    assert str(model.root_client.base_url) == f"{GATEWAY_BASE_URL}/providers/openai/"


def test_openai_model_uses_the_provider_default_base_with_no_gateway(monkeypatch):
    # _openai_model(None) is only ever called once _respond_with_openai has confirmed a direct
    # key is present - same precondition here, so construction doesn't fail for a missing one.
    # openai_api_base itself stays None here (only ChatOpenAI's own default-base resolution sets
    # it, root_client.base_url is the one attribute that is always populated either way).
    monkeypatch.setenv("OPENAI_API_KEY", "sk-direct-key")
    model = _openai_model(None)
    assert model.openai_api_base is None
    assert "providers/openai" not in str(model.root_client.base_url)


def test_anthropic_gateway_returns_chatopen_ai_pointing_at_anthropic_provider():
    """Through Mind the gateway normalises to OpenAI format, so the Anthropic gateway path
    must be a ChatOpenAI whose base_url is the ``/providers/anthropic`` path."""
    model = _anthropic_model(GATEWAY_BASE_URL)
    assert isinstance(model, ChatOpenAI)
    assert str(model.root_client.base_url) == f"{GATEWAY_BASE_URL}/providers/anthropic/"


def test_anthropic_direct_key_returns_chat_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-key")
    model = _anthropic_model(None)
    assert isinstance(model, ChatAnthropic)
    assert "providers/anthropic" not in model.anthropic_api_url


def test_gateway_mode_needs_no_api_key_of_either_provider(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _openai_model(GATEWAY_BASE_URL)
    _anthropic_model(GATEWAY_BASE_URL)
