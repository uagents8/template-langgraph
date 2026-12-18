"""Mind first, then the agent's own key, then the "add a key" reply.

The platform sets Mind's address on every agent, also in a workspace that never connected a
model there (or has no Mind at all). Before this, the template then sent every message to Mind
and answered with mode "error" - even with a perfectly good OPENAI_API_KEY on the agent.

These tests use the real OpenAI and Anthropic clients with a fake network (an httpx mock
transport), so what is checked is the real error each client raises for each answer Mind can
give: no such address, no answer to the connection, "route not found", "no backends available",
a provider's own JSON error. Only the network is fake.

The gateway (agentgateway) normalizes every provider's response to the OpenAI ``choices`` shape,
so the Anthropic gateway path uses ChatOpenAI (httpx) while the direct-key path uses
ChatAnthropic (httpx2) (#3666).  The parametrization carries separate httpx modules and reply
fixtures for each side.
"""

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

import main

client = TestClient(main.app)

MIND_URL = "http://mind.example.internal:8080"

OPENAI_REPLY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-6-luna",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Paris"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
ANTHROPIC_REPLY = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Paris"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
OPENAI_UNKNOWN_MODEL = {
    "error": {"message": "The model `x` does not exist", "type": "invalid_request_error", "code": "model_not_found"}
}


def _mind_not_there(httpx_module):
    def handler(request):
        raise httpx_module.ConnectError("Name or service not known", request=request)

    return handler


def _mind_answers(httpx_module, status, *, text=None, body=None):
    def handler(request):
        if text is not None:
            return httpx_module.Response(status, text=text, headers={"content-type": "text/plain"})
        return httpx_module.Response(status, json=body)

    return handler


def _mind_never_answers_the_connection(httpx_module):
    def handler(request):
        raise httpx_module.ConnectTimeout("timed out", request=request)

    return handler


class _Network:
    """Records which side was called: Mind, or the provider directly with the agent's own key."""

    def __init__(self, mind_handler, direct_handler):
        self.mind_handler = mind_handler
        self.direct_handler = direct_handler
        self.calls = []

    def handler_for(self, gateway_url):
        side = "mind" if gateway_url else "direct"
        inner = self.mind_handler if gateway_url else self.direct_handler

        def handler(request):
            self.calls.append(side)
            if gateway_url:
                assert str(request.url).startswith(f"{gateway_url}/providers/")
            return inner(request)

        return handler


def _use_network(monkeypatch, provider, network):
    """Swaps the model builder for one with the same settings and a fake network."""
    if provider == "openai":

        def build(gateway_url):
            http_client = httpx.Client(transport=httpx.MockTransport(network.handler_for(gateway_url)))
            if gateway_url:
                return ChatOpenAI(
                    model="gpt-6-luna",
                    base_url=f"{gateway_url}/providers/openai",
                    api_key=main._GATEWAY_PLACEHOLDER_KEY,
                    max_retries=0,
                    http_client=http_client,
                )
            return ChatOpenAI(model="gpt-6-luna", max_retries=0, http_client=http_client)

        monkeypatch.setattr(main, "_openai_model", build)
    else:

        def build(gateway_url):
            if gateway_url:
                http_client = httpx.Client(transport=httpx.MockTransport(network.handler_for(gateway_url)))
                return ChatOpenAI(
                    model="claude-haiku-5-5",
                    base_url=f"{gateway_url}/providers/anthropic",
                    api_key=main._GATEWAY_PLACEHOLDER_KEY,
                    max_retries=0,
                    http_client=http_client,
                )
            http_client = httpx2.Client(transport=httpx2.MockTransport(network.handler_for(gateway_url)))
            return ChatAnthropic(
                model="claude-haiku-5-5", max_tokens=main.ANTHROPIC_MAX_TOKENS, max_retries=0, http_client=http_client
            )

        monkeypatch.setattr(main, "_anthropic_model", build)


PROVIDERS = [
    pytest.param("openai", "OPENAI_API_KEY", httpx, httpx, OPENAI_REPLY, OPENAI_REPLY, id="openai"),
    pytest.param("anthropic", "ANTHROPIC_API_KEY", httpx, httpx2, OPENAI_REPLY, ANTHROPIC_REPLY, id="anthropic"),
]


def _ask(monkeypatch, provider, *, mind_url=MIND_URL, mind_var="AGENTGATEWAY_BASE_URL"):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    if mind_url:
        monkeypatch.setenv(mind_var, mind_url)
    return client.post("/chat", json={"message": "What is the capital of France?"}).json()


@pytest.mark.parametrize(
    ("provider", "key_var", "gateway_httpx", "direct_httpx", "gateway_reply", "direct_reply"), PROVIDERS
)
@pytest.mark.parametrize("answer", ["no-mind", "no-answer", "route-not-found", "no-backends"])
def test_without_a_model_in_mind_the_agents_own_key_answers(
    monkeypatch, provider, key_var, gateway_httpx, direct_httpx, gateway_reply, direct_reply, answer
):
    mind_handler = {
        "no-mind": _mind_not_there(gateway_httpx),
        "no-answer": _mind_never_answers_the_connection(gateway_httpx),
        "route-not-found": _mind_answers(gateway_httpx, 404, text="route not found"),
        "no-backends": _mind_answers(gateway_httpx, 500, text="no backends available"),
    }[answer]
    network = _Network(mind_handler, _mind_answers(direct_httpx, 200, body=direct_reply))
    _use_network(monkeypatch, provider, network)
    monkeypatch.setenv(key_var, "sk-own-key")

    body = _ask(monkeypatch, provider)

    assert body["mode"] == "model"
    assert body["reply"] == "Paris"
    assert network.calls == ["mind", "direct"]


@pytest.mark.parametrize(
    ("provider", "key_var", "gateway_httpx", "direct_httpx", "gateway_reply", "direct_reply"), PROVIDERS
)
@pytest.mark.parametrize("answer", ["no-mind", "no-answer", "route-not-found", "no-backends"])
def test_without_a_model_in_mind_or_a_key_the_add_a_key_reply_comes_back(
    monkeypatch, provider, key_var, gateway_httpx, direct_httpx, gateway_reply, direct_reply, answer
):
    mind_handler = {
        "no-mind": _mind_not_there(gateway_httpx),
        "no-answer": _mind_never_answers_the_connection(gateway_httpx),
        "route-not-found": _mind_answers(gateway_httpx, 404, text="route not found"),
        "no-backends": _mind_answers(gateway_httpx, 500, text="no backends available"),
    }[answer]
    network = _Network(mind_handler, _mind_answers(direct_httpx, 200, body=direct_reply))
    _use_network(monkeypatch, provider, network)

    body = _ask(monkeypatch, provider)

    assert body == {
        "message": "What is the capital of France?",
        "reply": main.NO_KEY_MESSAGE,
        "mode": "stub",
    }
    assert network.calls == ["mind"]


@pytest.mark.parametrize(
    ("provider", "key_var", "gateway_httpx", "direct_httpx", "gateway_reply", "direct_reply"), PROVIDERS
)
def test_a_model_in_mind_answers_even_with_an_own_key_set(
    monkeypatch, provider, key_var, gateway_httpx, direct_httpx, gateway_reply, direct_reply
):
    network = _Network(
        _mind_answers(gateway_httpx, 200, body=gateway_reply),
        _mind_answers(direct_httpx, 200, body=direct_reply),
    )
    _use_network(monkeypatch, provider, network)
    monkeypatch.setenv(key_var, "sk-own-key")

    body = _ask(monkeypatch, provider)

    assert body["mode"] == "gateway"
    assert body["reply"] == "Paris"
    assert network.calls == ["mind"]


def test_a_providers_own_error_through_mind_is_an_error_not_a_fallback(monkeypatch):
    # An unknown MODEL_NAME: Mind has the model's provider, the provider says no. Falling back to
    # the agent's own key (or the "add a key" reply) would hide what is actually wrong.
    network = _Network(
        _mind_answers(httpx, 404, body=OPENAI_UNKNOWN_MODEL), _mind_answers(httpx, 200, body=OPENAI_REPLY)
    )
    _use_network(monkeypatch, "openai", network)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, "openai")

    assert body["mode"] == "error"
    assert body["reply"].startswith("The model call failed (")
    assert "NotFoundError)" in body["reply"]
    assert network.calls == ["mind"]


def test_a_wrong_own_key_after_mind_has_no_model_is_an_error(monkeypatch):
    unauthorized = {"error": {"message": "Incorrect API key provided: sk-ow****key", "type": "invalid_request_error"}}
    network = _Network(_mind_answers(httpx, 404, text="route not found"), _mind_answers(httpx, 401, body=unauthorized))
    _use_network(monkeypatch, "openai", network)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, "openai")

    assert body["mode"] == "error"
    assert "AuthenticationError)" in body["reply"]
    assert "sk-" not in body["reply"]
    assert network.calls == ["mind", "direct"]


def test_with_no_mind_address_the_own_key_is_used_directly(monkeypatch):
    network = _Network(_mind_not_there(httpx), _mind_answers(httpx, 200, body=OPENAI_REPLY))
    _use_network(monkeypatch, "openai", network)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-own-key")

    body = _ask(monkeypatch, "openai", mind_url=None)

    assert body["mode"] == "model"
    assert network.calls == ["direct"]


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"AGENTGATEWAY_BASE_URL": "http://a:8080"}, "http://a:8080"),
        (
            {"AGENTGATEWAY_BASE_URL": "http://a:8080", "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1"},
            "http://a:8080/agents/1",
        ),
        (
            {
                "AGENTGATEWAY_BASE_URL": "http://a:8080",
                "AGENTGATEWAY_LLM_BASE_URL": "http://a:8080/agents/1",
                "MIND_MODEL_BASE_URL": "http://a:8080/agents/1/",
            },
            "http://a:8080/agents/1",
        ),
        ({"MIND_MODEL_BASE_URL": "  "}, None),
        ({}, None),
    ],
)
def test_mind_url_prefers_the_model_address(monkeypatch, env, expected):
    # The model address carries the per-agent prefix an agent with masking on needs; the plain
    # address is the older name, still read so an agent from an older deploy keeps working.
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert main._mind_url() == expected


def test_the_mind_clients_do_not_retry_so_the_fallback_is_immediate():
    assert main._openai_model(MIND_URL).max_retries == 0
    assert main._anthropic_model(MIND_URL).max_retries == 0


def test_the_no_key_reply_names_both_ways_to_get_a_model():
    assert "Mind" in main.NO_KEY_MESSAGE
    assert "OPENAI_API_KEY" in main.NO_KEY_MESSAGE
