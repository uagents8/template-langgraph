"""AGENTGATEWAY_BASE_URL (the Mind/Model Router connection) points the real LangChain chat
client at the platform's own gateway instead of the provider's default base URL - checked here
at the construction layer (_openai_model/_anthropic_model), the same split _respond_with_openai/
_respond_with_anthropic use so a test can inspect the client without making a real network call
(ChatOpenAI/ChatAnthropic don't connect until invoke()).

langchain-openai/langchain-anthropic are dev-only dependencies here (requirements-dev.txt) -
requirements.txt, what the platform actually deploys, still doesn't install either by default;
a customer who wants a real model, gateway or direct, still has to add the matching one
themselves (see README.md's "Use a real model")."""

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


def test_anthropic_model_points_at_the_gateway_when_a_base_url_is_given():
    model = _anthropic_model(GATEWAY_BASE_URL)
    assert model.anthropic_api_url == f"{GATEWAY_BASE_URL}/providers/anthropic"


def test_anthropic_model_uses_the_provider_default_base_with_no_gateway(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-direct-key")
    model = _anthropic_model(None)
    assert "providers/anthropic" not in model.anthropic_api_url


def test_gateway_mode_needs_no_api_key_of_either_provider(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    _openai_model(GATEWAY_BASE_URL)
    _anthropic_model(GATEWAY_BASE_URL)
