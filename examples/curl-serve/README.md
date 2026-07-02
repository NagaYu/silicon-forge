# Talk to `silicon-forge serve` with curl (or any OpenAI client)

Start the server with a model you've pulled:

```bash
silicon-forge pull smollm2:135m     # once
silicon-forge serve smollm2:135m    # http://127.0.0.1:11435/v1
```

## List models

```bash
curl http://127.0.0.1:11435/v1/models
```

## Chat completion

```bash
curl http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "smollm2:135m",
    "messages": [{"role": "user", "content": "Write a haiku about unified memory."}],
    "max_tokens": 60
  }'
```

## Streaming (SSE)

```bash
curl -N http://127.0.0.1:11435/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Count to five."}],
    "stream": true
  }'
```

## Official OpenAI Python SDK

No adapter needed — just point `base_url` at the server:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="smollm2:135m",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(resp.choices[0].message.content)
```

Supported request parameters: `messages`, `max_tokens` / `max_completion_tokens`,
`temperature`, `top_p`, `stop`, `stream`. Others are accepted and ignored,
following OpenAI-compatible server convention. The server hosts one model;
whatever `model` id a client sends, responses report the actually-served name
(`/v1/models` lists it).
