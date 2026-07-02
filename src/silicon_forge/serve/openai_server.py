"""A local OpenAI-compatible HTTP server on the standard library only.

Endpoints:

- ``GET  /v1/models`` — list the served model
- ``POST /v1/chat/completions`` — chat completions, streaming (SSE) and
  non-streaming

This is the project's one integration surface: anything that speaks the
OpenAI API (curl, LiteLLM, LangChain, local-first-llm's generic backend, …)
works against it with zero glue code. Interoperability through a shared open
protocol — never a code dependency.

Compatibility notes (documented, not hidden):

- The server hosts exactly one model. Following local-server convention
  (Ollama, llama.cpp server), the ``model`` field of a request is accepted
  as-is and the response reports the actually-served model name, so clients
  with a hardcoded model id still work. ``/v1/models`` tells the truth.
- Supported request params: ``messages``, ``max_tokens`` /
  ``max_completion_tokens``, ``temperature``, ``top_p``, ``stop``,
  ``stream``. Unsupported params are ignored, as OpenAI-compatible servers
  conventionally do.
- Requests are served one generation at a time (a lock serializes access to
  the model); concurrent requests queue rather than fail.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from silicon_forge import __version__


class RequestError(ValueError):
    """A client error, mapped to an OpenAI-style error response."""

    def __init__(self, message: str, status: int = 400, code: str | None = None):
        super().__init__(message)
        self.status = status
        self.code = code


@dataclass
class GenerationChunk:
    """One streamed piece of text from a backend."""

    text: str
    finish_reason: str | None = None  # set on the final chunk: 'stop' | 'length'
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class ChatParams:
    messages: list[dict]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 1.0
    stop: list[str] = field(default_factory=list)
    stream: bool = False


def validate_chat_request(body: dict) -> ChatParams:
    """Validate a /v1/chat/completions body into ChatParams (raises RequestError)."""
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("'messages' must be a non-empty array")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict) or "role" not in msg or "content" not in msg:
            raise RequestError(f"messages[{i}] must be an object with 'role' and 'content'")
        if not isinstance(msg["content"], str):
            raise RequestError(
                f"messages[{i}].content must be a string "
                "(multimodal content parts are not supported)"
            )

    max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 512))
    if not isinstance(max_tokens, int) or max_tokens < 1:
        raise RequestError("'max_tokens' must be a positive integer")

    temperature = body.get("temperature", 0.7)
    if not isinstance(temperature, int | float) or temperature < 0:
        raise RequestError("'temperature' must be a non-negative number")

    top_p = body.get("top_p", 1.0)
    if not isinstance(top_p, int | float) or not 0 < top_p <= 1:
        raise RequestError("'top_p' must be in (0, 1]")

    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
        raise RequestError("'stop' must be a string or an array of strings")

    return ChatParams(
        messages=messages,
        max_tokens=max_tokens,
        temperature=float(temperature),
        top_p=float(top_p),
        stop=stop,
        stream=bool(body.get("stream", False)),
    )


def error_body(message: str, status: int, code: str | None = None) -> dict:
    kind = "invalid_request_error" if status < 500 else "server_error"
    return {"error": {"message": message, "type": kind, "param": None, "code": code}}


def _new_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:24]}"


def completion_response(model_name: str, chunks: list[GenerationChunk]) -> dict:
    """Assemble the non-streaming response object from collected chunks."""
    final = chunks[-1] if chunks else GenerationChunk(text="", finish_reason="stop")
    text = "".join(c.text for c in chunks)
    return {
        "id": _new_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": final.finish_reason or "stop",
            }
        ],
        "usage": {
            "prompt_tokens": final.prompt_tokens,
            "completion_tokens": final.completion_tokens,
            "total_tokens": final.prompt_tokens + final.completion_tokens,
        },
    }


def stream_events(model_name: str, chunks: Iterable[GenerationChunk]) -> Iterator[str]:
    """Turn backend chunks into OpenAI-style SSE lines (including [DONE])."""
    completion_id = _new_id()
    created = int(time.time())

    def event(delta: dict, finish_reason: str | None) -> str:
        payload = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(payload)}\n\n"

    yield event({"role": "assistant", "content": ""}, None)
    for chunk in chunks:
        if chunk.text:
            yield event({"content": chunk.text}, None)
        if chunk.finish_reason is not None:
            yield event({}, chunk.finish_reason)
    yield "data: [DONE]\n\n"


def apply_stop_sequences(
    chunks: Iterable[GenerationChunk], stop: list[str]
) -> Iterator[GenerationChunk]:
    """Wrap a chunk stream, truncating at the first stop sequence.

    Buffers just enough text to catch stop strings that straddle chunk
    boundaries; emits a final chunk with finish_reason='stop' when one hits.
    """
    if not stop:
        yield from chunks
        return

    longest = max(len(s) for s in stop)
    buffer = ""
    last_meta = GenerationChunk(text="")
    for chunk in chunks:
        last_meta = chunk
        buffer += chunk.text
        hit_at = min((i for s in stop if (i := buffer.find(s)) != -1), default=-1)
        if hit_at != -1:
            yield GenerationChunk(
                text=buffer[:hit_at],
                finish_reason="stop",
                prompt_tokens=chunk.prompt_tokens,
                completion_tokens=chunk.completion_tokens,
            )
            return
        # Emit everything that can no longer be part of a stop sequence.
        safe = len(buffer) - (longest - 1)
        if safe > 0:
            yield GenerationChunk(text=buffer[:safe])
            buffer = buffer[safe:]
        if chunk.finish_reason is not None:
            yield GenerationChunk(
                text=buffer,
                finish_reason=chunk.finish_reason,
                prompt_tokens=chunk.prompt_tokens,
                completion_tokens=chunk.completion_tokens,
            )
            return
    # Backend ended without a finish_reason (shouldn't happen; be safe).
    yield GenerationChunk(
        text=buffer,
        finish_reason=last_meta.finish_reason or "stop",
        prompt_tokens=last_meta.prompt_tokens,
        completion_tokens=last_meta.completion_tokens,
    )


class MLXBackend:
    """Generation backend on mlx-lm. One instance = one loaded model."""

    def __init__(self, model_path):
        from mlx_lm import load

        self.model, self.tokenizer = load(str(model_path))
        self._lock = threading.Lock()

    def generate(self, params: ChatParams):
        """Yield GenerationChunks for a chat request (thread-safe: serialized)."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(params.messages, add_generation_prompt=True)
        with self._lock:
            for response in stream_generate(
                self.model,
                self.tokenizer,
                prompt=prompt,
                max_tokens=params.max_tokens,
                sampler=make_sampler(temp=params.temperature, top_p=params.top_p),
            ):
                yield GenerationChunk(
                    text=response.text,
                    finish_reason=response.finish_reason,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.generation_tokens,
                )


class OpenAIHandler(BaseHTTPRequestHandler):
    """Routes OpenAI-shaped requests to the backend. State lives on the server."""

    server_version = f"silicon-forge/{__version__}"
    protocol_version = "HTTP/1.1"

    # -- helpers ------------------------------------------------------------

    def _send_json(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error_json(self, exc: RequestError) -> None:
        self._send_json(exc.status, error_body(str(exc), exc.status, exc.code))

    def log_message(self, fmt, *args):  # quieter default logging
        print(f"[serve] {self.address_string()} {fmt % args}")

    # -- routes -------------------------------------------------------------

    def do_GET(self) -> None:
        if self.path.rstrip("/") == "/v1/models":
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_name,
                            "object": "model",
                            "created": self.server.started_at,
                            "owned_by": "silicon-forge",
                        }
                    ],
                },
            )
        else:
            self._send_error_json(RequestError(f"unknown path {self.path}", status=404))

    def do_POST(self) -> None:
        if self.path.rstrip("/") != "/v1/chat/completions":
            self._send_error_json(RequestError(f"unknown path {self.path}", status=404))
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                raise RequestError("empty request body")
            try:
                body = json.loads(self.rfile.read(length))
            except json.JSONDecodeError as exc:
                raise RequestError(f"invalid JSON: {exc}") from exc
            params = validate_chat_request(body)
        except RequestError as exc:
            self._send_error_json(exc)
            return

        chunks = apply_stop_sequences(self.server.backend.generate(params), params.stop)
        model_name = self.server.model_name

        if not params.stream:
            response = completion_response(model_name, list(chunks))
            self._send_json(200, response)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            for event in stream_events(model_name, chunks):
                self.wfile.write(event.encode())
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client hung up mid-stream; nothing to clean up


class ForgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, backend, model_name: str):
        super().__init__(address, OpenAIHandler)
        self.backend = backend
        self.model_name = model_name
        self.started_at = int(time.time())


def make_server(model_path, model_name: str, host: str, port: int) -> ForgeHTTPServer:
    """Load the model and bind the server (does not start serving)."""
    backend = MLXBackend(model_path)
    return ForgeHTTPServer((host, port), backend, model_name)


def serve_forever(server: ForgeHTTPServer) -> None:
    host, port = server.server_address[:2]
    print(f"serving {server.model_name} at http://{host}:{port}/v1")
    print("try it:")
    print(
        f"  curl http://{host}:{port}/v1/chat/completions -H 'Content-Type: application/json' "
        f'-d \'{{"model": "{server.model_name}", '
        '"messages": [{"role": "user", "content": "Hello!"}]}\''
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down")
    finally:
        server.server_close()
