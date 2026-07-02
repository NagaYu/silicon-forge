# Using silicon-forge as a backend for local-first-llm

**This is interoperability through a shared open protocol — not a dependency.**

[`local-first-llm`](https://github.com/nagaoyuta/local-first-llm) is a separate,
standalone project with a generic `openai-compatible` backend adapter that can
talk to *any* endpoint speaking the OpenAI chat-completions API. `silicon-forge
serve` exposes exactly that API. Point one at the other and they compose —
with **zero glue code, zero imports, zero special-casing in either project**.
The exact same wiring works with LiteLLM, LangChain, the official OpenAI SDKs,
or plain `fetch`.

Neither project knows the other exists. That's the point.

## 1. Start a silicon-forge server

```bash
silicon-forge pull smollm2:135m
silicon-forge serve smollm2:135m        # → http://127.0.0.1:11435/v1
```

## 2. Point local-first-llm's generic OpenAI-compatible backend at it

The only thing the adapter needs is the base URL (see local-first-llm's README
for its current configuration syntax):

```js
// local-first-llm: generic openai-compatible backend — nothing
// silicon-forge-specific in this configuration.
const backend = {
  type: "openai-compatible",
  baseUrl: "http://127.0.0.1:11435/v1",
  model: "smollm2:135m",
};
```

## 3. Or prove the protocol with nothing but fetch

[`chat.mjs`](./chat.mjs) in this directory is the whole protocol, demonstrated
with zero libraries:

```bash
node chat.mjs
```

## Why it's built this way

The portfolio rule both projects follow: every tool must be fully useful on
its own, and integration happens only through generic, open mechanisms —
an HTTP API shape anyone implements, a plain-JSON catalog anyone parses.
No package dependency between sibling projects, ever.
