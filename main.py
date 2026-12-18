"""A LangGraph agent behind FastAPI - the uAgents8 "LangGraph" template.

Kept close to a small, proven shape - one tool node, one model node, pinned dependencies.
`langchain-openai` and `langchain-anthropic` are installed (requirements.txt) but imported lazily
inside respond(), so an agent with no key never loads them and its footprint stays small.

  GET  /      health - the platform only checks that the port accepts connections
  POST /chat  {"message": "..."} -> {"message", "reply", "mode"}

Provider: set LLM_PROVIDER to "openai" (default) or "anthropic". Two ways to get a real model
for that provider, tried in this order on every message:
  "gateway" - the workspace connected this provider in Mind (Mind -> AI Models). The platform
              sets Mind's address on every agent (see _mind_url()), so this template always
              tries Mind first; no key of any kind is read from this agent in this mode - Mind
              holds the real one and adds it to the request.
  "model"   - Mind has no model of this provider (or this workspace has no Mind), and the
              matching OPENAI_API_KEY / ANTHROPIC_API_KEY is set directly on this agent.
Both libraries ship in requirements.txt, so either way works with no code change, and a model
connected in Mind later is picked up on the next message, without a redeploy. With neither
configured, the template still starts and answers - see NO_KEY_MESSAGE below, a deliberately
better first impression than refusing to boot. A failed model call (a wrong key, an unknown
model name, a rate limit) is answered too, with mode "error" - see _invoke().

Make it yours: replace the body of respond().
"""

import ast
import logging
import operator
import os
from typing import TypedDict

import uvicorn
from fastapi import FastAPI
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

AGENT_NAME = "template-langgraph"

NO_KEY_MESSAGE = (
    "I can do simple arithmetic without a key. For anything else, connect a model in Mind "
    '(AI Models, no redeploy needed) or add your own API key: set LLM_PROVIDER to "openai" or '
    '"anthropic" and the matching OPENAI_API_KEY or ANTHROPIC_API_KEY under Environment '
    "Variables (Sensitive on), then redeploy."
)

# The Anthropic model used when MODEL_NAME is unset. A retired model id fails every call, so keep
# this on a current model (https://platform.claude.com/docs/en/about-claude/models/overview).
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"
# Explicit, so the request stays a short, non-streaming chat reply: left unset, the library asks
# for the model's full output limit.
ANTHROPIC_MAX_TOKENS = 16000

MODEL_ERROR_MESSAGE = (
    "The model call failed ({error}). Check the API key (or your Mind connection) and MODEL_NAME "
    "under Environment Variables - a changed variable needs a redeploy - or try again in a moment."
)

logger = logging.getLogger(AGENT_NAME)


class State(TypedDict):
    message: str
    reply: str
    mode: str  # "tool", "stub", "model", "gateway" or "error"


# --- calculate: a tool node, no model involved -------------------------------

_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _evaluate(node: ast.AST) -> float:
    """Evaluate + - * / and parentheses on numbers; anything else raises ValueError."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    raise ValueError("unsupported expression")


def _arithmetic(message: str) -> str | None:
    """The expression inside `message`, if the whole message is just arithmetic."""
    expression = message.strip().lower().removeprefix("what is").strip().rstrip("?= ")
    if not expression or not any(ch.isdigit() for ch in expression):
        return None
    if any(ch not in "0123456789+-*/(). " for ch in expression):
        return None
    return expression


def route(state: State) -> str:
    return "calculate" if _arithmetic(state["message"]) else "respond"


def calculate(state: State) -> dict:
    expression = _arithmetic(state["message"]) or ""
    try:
        result = _evaluate(ast.parse(expression, mode="eval"))
    except (SyntaxError, ValueError, ArithmeticError):
        return {"reply": f"I could not calculate {expression!r}.", "mode": "tool"}
    return {"reply": f"{expression} = {result:g}", "mode": "tool"}


# --- respond: where the language model goes ----------------------------------


# Mind's address for model calls - set by the platform, never by you, on every agent of a
# workspace. Set does NOT mean a model is connected there: a workspace that never connected one
# (or has no Mind at all) has the address too, which is why _invoke() treats "Mind has no model"
# as "try this agent's own key" rather than as an error. The first name is the current one;
# the other two are older names the platform still sets, read so an agent keeps working whichever
# one its deploy got.
_MIND_URL_VARS = ("MIND_MODEL_BASE_URL", "AGENTGATEWAY_LLM_BASE_URL", "AGENTGATEWAY_BASE_URL")

# "/providers/<provider>" is the fixed path each connected provider answers on - same for every
# workspace, not something you configure here. No API key of any kind is sent from this agent
# to Mind: Mind holds the real one and adds it server-side, so `api_key` below is a
# required-but-unused placeholder for the LangChain client's own constructor, never a credential.
_GATEWAY_PLACEHOLDER_KEY = "unused-gateway-injects-the-real-key"


def _mind_url() -> str | None:
    for name in _MIND_URL_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            return value.rstrip("/")
    return None


def _openai_model(gateway_url: str | None):
    """Builds the ChatOpenAI client - split out from _respond_with_openai so a test can inspect
    it (its own base_url) without making a real network call via .invoke()."""
    from langchain_openai import ChatOpenAI  # imported here, not at the top: only the model path needs it

    model_name = os.environ.get("MODEL_NAME", "gpt-6-luna")
    if gateway_url:
        # max_retries=0: a workspace without a model in Mind must fall through to the agent's
        # own key at once, not after the client's own retries.
        return ChatOpenAI(
            model=model_name,
            base_url=f"{gateway_url}/providers/openai",
            api_key=_GATEWAY_PLACEHOLDER_KEY,
            max_retries=0,
        )
    return ChatOpenAI(model=model_name)


def _anthropic_model(gateway_url: str | None):
    """Same split as _openai_model, for ChatAnthropic.

    Through Mind the gateway normalizes every provider's response to the OpenAI ``choices`` shape
    (agentgateway v1.8's "Completions" route type, confirmed live 2026-12-03 in
    ``build_llm_backend_spec``'s docstring).  ``ChatAnthropic`` expects Anthropic's own response
    format, so calling it through Mind breaks deserialization.  The gateway path therefore uses
    ``ChatOpenAI`` — model name in the request body is ignored anyway (pinned in the backend
    spec) and the response is already OpenAI-shaped.  The direct-key path still uses
    ``ChatAnthropic`` against the real Anthropic API (#3666)."""
    model_name = os.environ.get("MODEL_NAME", DEFAULT_ANTHROPIC_MODEL)
    if gateway_url:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            base_url=f"{gateway_url}/providers/anthropic",
            api_key=_GATEWAY_PLACEHOLDER_KEY,
            max_retries=0,
        )
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model_name, max_tokens=ANTHROPIC_MAX_TOKENS)


# The plain-text answers Mind itself gives when it has nothing for this provider: no route for
# it ("route not found", 404) or a route left without a model ("no backends available"). A
# provider's own errors - an unknown MODEL_NAME, a wrong key - always come back as JSON.
_MIND_HAS_NO_MODEL_ANSWERS = {"route not found", "no backends available"}


def _mind_has_no_model(exc: Exception) -> bool:
    """True when a call to Mind never reached a model: Mind is not there (the address does not
    resolve, refuses the connection or never answers it) or has no model of this provider
    connected. A timeout counts as "never answered": Mind ends a model call that runs longer
    than five minutes with an answer of its own, so the client's own ten-minute timeout only
    fires when Mind did not answer at all."""
    chain, todo = [], [exc]
    while todo and len(chain) < 20:
        error = todo.pop(0)
        if error is None or any(error is seen for seen in chain):
            continue
        chain.append(error)
        todo += [error.__cause__, error.__context__]
    names = {cls.__name__ for error in chain for cls in type(error).__mro__}
    if "APIConnectionError" in names:  # also its subclass APITimeoutError
        return True
    return any(
        isinstance(getattr(error, "body", None), str) and error.body.strip().lower() in _MIND_HAS_NO_MODEL_ANSWERS
        for error in chain
    )


def _invoke(model, message: str, mode: str) -> dict | None:
    """Calls the model. A provider failure - a wrong or expired key, an unknown MODEL_NAME, a rate
    limit, a timeout - is answered with mode "error" instead of raised: raised, it turned every
    non-arithmetic message into a bare 500. The exception itself goes to the agent's logs, never
    into the reply (its text can name the request or part of the key).

    For a call through Mind (mode "gateway"), returns None instead when Mind has no model of this
    provider - the caller then tries the agent's own key."""
    try:
        reply = model.invoke(message)
    except Exception as exc:
        if mode == "gateway" and _mind_has_no_model(exc):
            logger.info("Mind has no model of this provider; trying this agent's own key")
            return None
        logger.exception("model call failed")
        return {"reply": MODEL_ERROR_MESSAGE.format(error=type(exc).__name__), "mode": "error"}
    # .text, not .content: a model that thinks first answers with a list of blocks (a thinking
    # block, then the text); .text is only the text, for every provider.
    return {"reply": str(reply.text), "mode": mode}


def _respond_with(message: str, build_model, key_var: str, library: str) -> dict:
    """Mind first, then this agent's own key, then NO_KEY_MESSAGE."""
    try:
        gateway_url = _mind_url()
        if gateway_url:
            answer = _invoke(build_model(gateway_url), message, "gateway")
            if answer is not None:
                return answer
        if not os.environ.get(key_var):
            return {"reply": NO_KEY_MESSAGE, "mode": "stub"}
        return _invoke(build_model(None), message, "model")
    except ImportError:
        return {
            "reply": f"{library} is not installed - add it back to requirements.txt to use a real model.",
            "mode": "stub",
        }


def _respond_with_openai(message: str) -> dict:
    return _respond_with(message, _openai_model, "OPENAI_API_KEY", "langchain-openai")


def _respond_with_anthropic(message: str) -> dict:
    return _respond_with(message, _anthropic_model, "ANTHROPIC_API_KEY", "langchain-anthropic")


def respond(state: State) -> dict:
    """Answer a message that is not arithmetic.

    Reads LLM_PROVIDER ("openai", the default, or "anthropic"), tries a model of that provider
    in Mind, then the matching key on this agent. With neither, this returns NO_KEY_MESSAGE
    (deterministic) instead of refusing to answer - the key is read from the environment, never
    from this file.
    """
    provider = os.environ.get("LLM_PROVIDER", "openai").strip().lower()
    if provider == "anthropic":
        return _respond_with_anthropic(state["message"])
    return _respond_with_openai(state["message"])


builder = StateGraph(State)
builder.add_node("calculate", calculate)
builder.add_node("respond", respond)
builder.add_conditional_edges(START, route, {"calculate": "calculate", "respond": "respond"})
builder.add_edge("calculate", END)
builder.add_edge("respond", END)
graph = builder.compile()

app = FastAPI(title=AGENT_NAME)


class Chat(BaseModel):
    message: str = Field(min_length=1, max_length=500)


@app.get("/")
def index() -> dict[str, str]:
    """A friendly status route. The platform does not call it: its check is that the port accepts connections."""
    return {"status": "ok", "agent": AGENT_NAME}


@app.post("/chat")
def chat(body: Chat) -> dict[str, str]:
    result = graph.invoke({"message": body.message, "reply": "", "mode": ""})
    return {"message": body.message, "reply": result["reply"], "mode": result["mode"]}


if __name__ == "__main__":
    # The platform sets PORT; listen on all interfaces, not just localhost.
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
