"""InvoiceAgent: a tiny workshop-invoice agent traced with Sentry.

Built for the DEV Sentry Agent Tracing Challenge. The agent runs a real
open-weight model locally through Ollama (free, no API key, works on a
small ARM server) and calls one tool (a safe calculator). Every step is
instrumented by hand with Sentry's GenAI span conventions:

    invoke_agent InvoiceAgent        (gen_ai.invoke_agent)
    ├── chat qwen2.5:0.5b            (gen_ai.chat, real token usage)
    ├── execute_tool calculate       (gen_ai.execute_tool)
    └── chat qwen2.5:0.5b            (gen_ai.chat)

Two modes run the same job so the traces can be diffed in Sentry:
  --mode fixed   concise prompt, arithmetic delegated to the tool.
  --mode broken  the whole job history is stuffed into the prompt
                 (wasted tokens), the model does the maths itself and
                 emits a malformed tool call ("45x6.5+120") that fails
                 before a retry succeeds.

Usage:
    ollama pull qwen2.5:0.5b
    pip install -r requirements.txt
    SENTRY_DSN=https://... python3 agent_demo.py --mode broken
    SENTRY_DSN=https://... python3 agent_demo.py --mode fixed
    python3 agent_demo.py --dry-run   # no Ollama/Sentry: stub model,
                                      # prints the span tree locally.
                                      # Never use stub runs as traces.

The DSN comes from the environment only; it is never hard-coded.
"""
from __future__ import annotations

import argparse
import ast
import json
import operator
import os
import re
import time
import urllib.request
import uuid
from dataclasses import dataclass, field

try:
    import sentry_sdk
    from sentry_sdk import ai as sentry_ai
except ImportError:  # dry mode without the SDK installed
    sentry_sdk = None
    sentry_ai = None

AGENT_NAME = "InvoiceAgent"
MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

JOB = (
    "Workshop job: 6.5 hours of labour at 45 EUR/hour plus 120 EUR in "
    "parts. Write the customer a two-sentence summary with the total."
)
# Irrelevant history the broken mode stuffs into every prompt.
JOB_HISTORY = " ".join(
    f"Old job {i}: oil change, tyres checked, customer paid by card, "
    f"next service in 12 months, invoice archived in folder {i}."
    for i in range(1, 41)
)


@dataclass
class SpanRecord:
    name: str
    op: str
    seconds: float
    attributes: dict = field(default_factory=dict)
    error: str | None = None


SPANS: list[SpanRecord] = []


class _Span:
    """One GenAI span: sent to Sentry when a DSN is set, always recorded
    locally so dry runs and tests can assert the trace shape."""

    def __init__(self, name: str, op: str, attributes: dict):
        self.name, self.op, self.attributes = name, op, dict(attributes)
        self._cm = None
        self._sentry_span = None

    def __enter__(self):
        self._t0 = time.perf_counter()
        if sentry_sdk is not None and os.environ.get("SENTRY_DSN"):
            attrs = {"sentry.op": self.op, **self.attributes}
            self._cm = sentry_sdk.start_span(name=self.name, attributes=attrs)
            self._sentry_span = self._cm.__enter__()
        return self

    def set_attribute(self, key, value):
        self.attributes[key] = value
        if self._sentry_span is not None:
            self._sentry_span.set_attribute(key, value)

    def __exit__(self, exc_type, exc, tb):
        record = SpanRecord(
            self.name, self.op, time.perf_counter() - self._t0,
            dict(self.attributes),
            error=exc_type.__name__ if exc_type else None,
        )
        if exc_type:
            record.attributes["error.type"] = exc_type.__name__
            if self._sentry_span is not None:
                self._sentry_span.set_attribute("error.type", exc_type.__name__)
                # No set_status(): sentry-sdk 3.1 Span has no such method;
                # propagating the exception marks the span status=error.
        SPANS.append(record)
        if self._cm is not None:
            self._cm.__exit__(exc_type, exc, tb)
        return False


def _chat_span():
    return _Span(
        f"chat {MODEL}", "gen_ai.chat",
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "ollama",
            "gen_ai.request.model": MODEL,
            "gen_ai.agent.name": AGENT_NAME,
        },
    )


def _tool_span(tool: str):
    return _Span(
        f"execute_tool {tool}", "gen_ai.execute_tool",
        {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool,
            "gen_ai.agent.name": AGENT_NAME,
        },
    )


# --- model clients ----------------------------------------------------------

@dataclass
class ModelReply:
    text: str
    input_tokens: int
    output_tokens: int


class OllamaClient:
    """Real local model. Token counts come from Ollama's own response
    (prompt_eval_count / eval_count), never estimated."""

    def chat(self, prompt: str) -> ModelReply:
        body = json.dumps({
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "options": {"temperature": 0, "seed": 42},
        }).encode()
        req = urllib.request.Request(
            f"{OLLAMA_HOST}/api/chat", data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
        return ModelReply(
            text=data["message"]["content"].strip(),
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )


class StubClient:
    """Deterministic stand-in for --dry-run and tests only. Token counts
    are word counts and are labelled as stub data on the span."""

    def chat(self, prompt: str) -> ModelReply:
        if "expression" in prompt.lower():
            # Mirror the real prompt: broken mode asks for an "x".
            text = "45x6.5+120" if "with an x" in prompt.lower() else "45*6.5+120"
        else:
            text = ("Your job is done: 6.5 hours of labour plus parts "
                    "comes to 412.50 EUR in total. Thank you!")
        return ModelReply(text, len(prompt.split()), len(text.split()))


def call_model(client, prompt: str) -> ModelReply:
    with _chat_span() as span:
        span.set_attribute("gen_ai.input.messages", json.dumps(
            [{"role": "user", "content": prompt}]))
        reply = client.chat(prompt)
        span.set_attribute("gen_ai.usage.input_tokens", reply.input_tokens)
        span.set_attribute("gen_ai.usage.output_tokens", reply.output_tokens)
        span.set_attribute(
            "gen_ai.usage.total_tokens",
            reply.input_tokens + reply.output_tokens)
        span.set_attribute("gen_ai.output.messages", json.dumps(
            [{"role": "assistant", "content": reply.text}]))
        if isinstance(client, StubClient):
            span.set_attribute("invoice_agent.stub_model", True)
        return reply


# --- tool -------------------------------------------------------------------

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub,
        ast.Mult: operator.mul, ast.Div: operator.truediv}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval(node.operand)
    raise ValueError(f"unsafe expression: {ast.dump(node)[:60]}")


def tool_calculate(expression: str) -> float:
    with _tool_span("calculate") as span:
        span.set_attribute("gen_ai.tool.call.arguments",
                           json.dumps({"expression": expression}))
        result = _eval(ast.parse(expression, mode="eval"))
        span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
        return float(result)



_EXPR_RE = re.compile(r"[0-9][0-9.,\s]*(?:[xX*+\-/][0-9.,\s]+)+")

def extract_expression(text: str, *, keep_x: bool = False) -> str:
    """Pull the arithmetic expression out of a tiny model's reply.

    qwen2.5:0.5b often wraps the expression in prose, backticks, an
    equals sign or a currency word. Broken mode keeps the ``x`` so the
    tool call genuinely fails in the trace; fixed mode normalises it.
    Decimal commas (6,5) become dots.
    """
    cleaned = text.replace("`", " ").replace("€", " ").replace("EUR", " ")
    cleaned = cleaned.replace("×", "x" if keep_x else "*")
    # Real qwen2.5:0.5b replies (18 dic): "6.5 hours x 45 EUR/hour +
    # 120 EUR = 315 EUR" — drop the unit words and anything after "=".
    cleaned = re.sub(r"/\s*hours?\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bhours?\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.split("=")[0]
    candidates = _EXPR_RE.findall(cleaned)
    if not candidates:
        raise ValueError(f"no arithmetic expression in model reply: {text[:80]!r}")
    # Prefer the candidate with most operands and a multiplication.
    best = max(candidates, key=lambda c: (
        len(re.findall(r"[0-9]+(?:[.,][0-9]+)?", c)),
        any(op in c for op in "xX*")))
    expr = re.sub(r"\s+", "", best).rstrip(".,")
    expr = re.sub(r"(\d),(\d)", r"\1.\2", expr)
    if not keep_x:
        expr = expr.replace("x", "*").replace("X", "*")
    return expr

# --- agent loop -------------------------------------------------------------

def run_agent(client, mode: str = "fixed") -> str:
    if sentry_ai is not None and os.environ.get("SENTRY_DSN"):
        sentry_ai.set_conversation_id(f"invoice-agent-{mode}-{uuid.uuid4().hex[:8]}")
    with _Span(f"invoke_agent {AGENT_NAME}", "gen_ai.invoke_agent",
               {"gen_ai.operation.name": "invoke_agent",
                "gen_ai.agent.name": AGENT_NAME}) as root:
        root.set_attribute("invoice_agent.mode", mode)
        if mode == "broken":
            # Bug 1: the entire job history rides along in the prompt.
            # Bug 2: the model is asked to do the arithmetic itself and
            # to emit the tool call freehand, so it produces "45x6.5+120".
            plan = call_model(
                client,
                f"{JOB_HISTORY}\n\n{JOB}\nReply with ONLY the arithmetic "
                "expression in this form: rate x hours + parts, with "
                "an x for multiplication. No words.")
            expression = extract_expression(plan.text, keep_x=True)
            try:
                total = tool_calculate(expression)
            except (ValueError, SyntaxError):
                # The trace shows the failed tool span; retry normalised.
                total = tool_calculate(extract_expression(expression))
            answer = call_model(
                client,
                f"{JOB_HISTORY}\n\n{JOB}\nThe total is {total:.2f} EUR. "
                "Write the summary now.")
        else:
            # Fixed: no history in the prompt, arithmetic always goes
            # through the tool with a normalised expression.
            plan = call_model(
                client,
                f"{JOB}\nReply with ONLY the arithmetic expression for "
                "the total, using * for multiplication, nothing else.")
            expression = extract_expression(plan.text)
            total = tool_calculate(expression)
            answer = call_model(
                client,
                f"{JOB}\nThe total is {total:.2f} EUR. Write the summary now.")
        if abs(total - 412.50) > 0.005:
            raise RuntimeError(
                f"tool computed {total:.2f}, expected 412.50 from "
                f"expression {expression!r}; rerun or use a larger model")
        root.set_attribute("invoice_agent.total_eur", total)
        return answer.text


def init_sentry() -> bool:
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        return False
    if sentry_sdk is None:
        raise SystemExit("SENTRY_DSN set but sentry-sdk is not installed: "
                         "pip install -r requirements.txt")
    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        environment="challenge",
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        auto_enabling_integrations=False,  # manual gen_ai spans only
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["broken", "fixed"], default="fixed")
    parser.add_argument("--dry-run", action="store_true",
                        help="stub model, no Sentry: print the span tree")
    args = parser.parse_args()

    if args.dry_run:
        client = StubClient()
    else:
        if not init_sentry():
            print("WARNING: no SENTRY_DSN set, traces stay local.")
        client = OllamaClient()

    try:
        answer = run_agent(client, mode=args.mode)
    finally:
        if sentry_sdk is not None and os.environ.get("SENTRY_DSN") and not args.dry_run:
            sentry_sdk.flush(timeout=10)  # short-lived CLI: do not lose spans
    print(f"MODE: {args.mode}")
    print("ANSWER:", answer)
    print("SPANS:")
    for s in SPANS:
        tokens = ""
        if "gen_ai.usage.total_tokens" in s.attributes:
            tokens = (f" in={s.attributes['gen_ai.usage.input_tokens']}"
                      f" out={s.attributes['gen_ai.usage.output_tokens']}")
        err = f" ERROR={s.error}" if s.error else ""
        print(f"  {s.name} [{s.op}] {s.seconds * 1000:.0f} ms{tokens}{err}")
    chats = [s for s in SPANS if s.op == "gen_ai.chat"]
    tools = [s for s in SPANS if s.op == "gen_ai.execute_tool"]
    root = [s for s in SPANS if s.op == "gen_ai.invoke_agent"]
    print("SUMMARY_JSON:", json.dumps({
        "mode": args.mode,
        "input_tokens": sum(s.attributes.get("gen_ai.usage.input_tokens", 0) for s in chats),
        "output_tokens": sum(s.attributes.get("gen_ai.usage.output_tokens", 0) for s in chats),
        "model_calls": len(chats), "tool_calls": len(tools),
        "tool_errors": sum(1 for s in tools if s.error),
        "wall_seconds": round(root[0].seconds, 3) if root else None,
        "stub_model": bool(chats and chats[0].attributes.get("invoice_agent.stub_model")),
    }))


if __name__ == "__main__":
    main()
