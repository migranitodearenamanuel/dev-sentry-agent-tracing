# InvoiceAgent — Sentry Agent Tracing Challenge demo

A tiny workshop-invoice agent traced with Sentry. It runs a real
open-weight model locally through [Ollama](https://ollama.com)
(`qwen2.5:0.5b`, free, no API key, works on a small ARM server) and
delegates all arithmetic to one tool: a safe calculator. Every step is
instrumented by hand with Sentry's GenAI span conventions:

```
invoke_agent InvoiceAgent        (gen_ai.invoke_agent)
├── chat qwen2.5:0.5b            (gen_ai.chat, real token usage)
├── execute_tool calculate       (gen_ai.execute_tool)
└── chat qwen2.5:0.5b            (gen_ai.chat)
```

Two modes run the exact same job (6.5 h × 45 EUR + 120 EUR parts =
412.50 EUR) so their traces can be diffed in Sentry:

- `--mode broken` — the first version: the whole old-job history is
  stuffed into every prompt (wasted tokens) and the model is asked to
  write multiplication with an `x`, so the tool call fails before a
  normalised retry succeeds.
- `--mode fixed` — concise prompt, expression format pinned,
  arithmetic always through the tool.

## Run it

```bash
ollama pull qwen2.5:0.5b
pip install -r requirements.txt
SENTRY_DSN=<your-dsn> python3 agent_demo.py --mode broken
SENTRY_DSN=<your-dsn> python3 agent_demo.py --mode fixed
```

The DSN comes from the environment only; never commit it. Each run
prints a `SUMMARY_JSON:` line (tokens, model/tool calls, tool errors,
wall time) to cross-check against the Sentry trace.

No Ollama handy? `python3 agent_demo.py --dry-run --mode broken` uses a
labelled stub model and prints the span tree locally. Stub runs are
for plumbing tests only — never present them as real traces.

## Tests

```bash
python3 -m unittest -v
```

9 tests: safe calculator, expression extraction from tiny-model prose,
trace shape and token attributes, broken tool call + retry, stuffed vs
concise prompt, wrong-total guard, stub labelling.

## Measured result (real local run, 18 Dec 2026)

Same job, same model, same answer — 412.50 EUR either way:

| Run | Input tokens | Output tokens | Tool errors | Wall time |
|---|---:|---:|---:|---:|
| broken | 2,782 | 68 | 1 | 6.85 s |
| fixed | 171 | 86 | 0 | 5.20 s |

The broken run spent ~16x the input tokens re-reading old-job history
and one rejected tool call (`45x6.5+120`). Sentry traces made both
visible; the final answer alone showed neither.

## Licence

MIT — see `LICENSE`.
