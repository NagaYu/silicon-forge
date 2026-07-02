"""Unit tests for the OpenAI-compatible server: request validation, response
shapes, SSE framing, and stop-sequence handling — all against a fake backend,
served over a real local HTTP socket. No MLX, no network beyond loopback."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from silicon_forge.serve import openai_server as srv
from silicon_forge.serve.openai_server import (
    ChatParams,
    ForgeHTTPServer,
    GenerationChunk,
    RequestError,
    apply_stop_sequences,
    completion_response,
    stream_events,
    validate_chat_request,
)


class FakeBackend:
    """Yields a fixed token stream, mimicking MLXBackend's chunk contract."""

    def __init__(self, pieces=("Hello", " world", "!"), finish_reason="stop"):
        self.pieces = pieces
        self.finish_reason = finish_reason
        self.requests: list[ChatParams] = []

    def generate(self, params: ChatParams):
        self.requests.append(params)
        for i, piece in enumerate(self.pieces):
            last = i == len(self.pieces) - 1
            yield GenerationChunk(
                text=piece,
                finish_reason=self.finish_reason if last else None,
                prompt_tokens=7,
                completion_tokens=i + 1,
            )


class TestValidateChatRequest:
    def test_minimal_valid_request(self):
        params = validate_chat_request({"messages": [{"role": "user", "content": "hi"}]})
        assert params.messages[0]["content"] == "hi"
        assert not params.stream

    def test_missing_messages_rejected(self):
        with pytest.raises(RequestError, match="messages"):
            validate_chat_request({})

    def test_non_string_content_rejected(self):
        with pytest.raises(RequestError, match="content"):
            validate_chat_request({"messages": [{"role": "user", "content": [{"a": 1}]}]})

    def test_max_completion_tokens_takes_precedence(self):
        params = validate_chat_request(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 5,
                "max_completion_tokens": 9,
            }
        )
        assert params.max_tokens == 9

    def test_string_stop_normalized_to_list(self):
        params = validate_chat_request(
            {"messages": [{"role": "user", "content": "hi"}], "stop": "END"}
        )
        assert params.stop == ["END"]

    @pytest.mark.parametrize(
        "override",
        [{"temperature": -1}, {"top_p": 0}, {"top_p": 1.5}, {"max_tokens": 0}, {"stop": [1]}],
    )
    def test_bad_params_rejected(self, override):
        with pytest.raises(RequestError):
            validate_chat_request({"messages": [{"role": "user", "content": "hi"}], **override})


class TestApplyStopSequences:
    def _chunks(self, pieces, finish="length"):
        for i, p in enumerate(pieces):
            yield GenerationChunk(text=p, finish_reason=finish if i == len(pieces) - 1 else None)

    def _text(self, chunks):
        chunks = list(chunks)
        return "".join(c.text for c in chunks), chunks[-1].finish_reason

    def test_no_stop_passthrough(self):
        text, reason = self._text(apply_stop_sequences(self._chunks(["a", "b"]), []))
        assert (text, reason) == ("ab", "length")

    def test_stop_inside_single_chunk(self):
        text, reason = self._text(apply_stop_sequences(self._chunks(["Hello END world"]), ["END"]))
        assert (text, reason) == ("Hello ", "stop")

    def test_stop_straddling_chunk_boundary(self):
        text, reason = self._text(
            apply_stop_sequences(self._chunks(["Hello EN", "D world"]), ["END"])
        )
        assert (text, reason) == ("Hello ", "stop")

    def test_no_hit_preserves_finish_reason(self):
        text, reason = self._text(apply_stop_sequences(self._chunks(["abc", "def"]), ["ZZZ"]))
        assert (text, reason) == ("abcdef", "length")


class TestResponseShapes:
    def test_completion_response_shape(self):
        chunks = list(FakeBackend().generate(ChatParams(messages=[])))
        resp = completion_response("smollm2:135m", chunks)
        assert resp["object"] == "chat.completion"
        assert resp["id"].startswith("chatcmpl-")
        assert resp["model"] == "smollm2:135m"
        choice = resp["choices"][0]
        assert choice["message"] == {"role": "assistant", "content": "Hello world!"}
        assert choice["finish_reason"] == "stop"
        assert resp["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}

    def test_stream_events_framing(self):
        events = list(stream_events("m", FakeBackend().generate(ChatParams(messages=[]))))
        assert all(e.startswith("data: ") and e.endswith("\n\n") for e in events)
        assert events[-1] == "data: [DONE]\n\n"
        payloads = [json.loads(e[len("data: ") :]) for e in events[:-1]]
        assert payloads[0]["choices"][0]["delta"]["role"] == "assistant"
        text = "".join(p["choices"][0]["delta"].get("content", "") for p in payloads)
        assert text == "Hello world!"
        assert payloads[-1]["choices"][0]["finish_reason"] == "stop"
        assert all(p["object"] == "chat.completion.chunk" for p in payloads)


@pytest.fixture
def live_server():
    """A real ForgeHTTPServer on an ephemeral loopback port, fake backend."""
    backend = FakeBackend()
    server = ForgeHTTPServer(("127.0.0.1", 0), backend, "smollm2:135m")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    yield base, backend
    server.shutdown()
    server.server_close()


def _post(base, path, body):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=5)


class TestHTTPEndpoints:
    def test_models_endpoint(self, live_server):
        base, _ = live_server
        with urllib.request.urlopen(base + "/v1/models", timeout=5) as resp:
            data = json.load(resp)
        assert data["object"] == "list"
        assert data["data"][0]["id"] == "smollm2:135m"

    def test_chat_completion_roundtrip(self, live_server):
        base, backend = live_server
        with _post(
            base,
            "/v1/chat/completions",
            {"model": "anything-goes", "messages": [{"role": "user", "content": "hi"}]},
        ) as resp:
            data = json.load(resp)
        # served model name reported regardless of requested id (documented)
        assert data["model"] == "smollm2:135m"
        assert data["choices"][0]["message"]["content"] == "Hello world!"
        assert backend.requests[0].messages == [{"role": "user", "content": "hi"}]

    def test_streaming_roundtrip(self, live_server):
        base, _ = live_server
        with _post(
            base,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stream": True},
        ) as resp:
            assert resp.headers["Content-Type"].startswith("text/event-stream")
            raw = resp.read().decode()
        events = [line for line in raw.split("\n\n") if line.startswith("data: ")]
        assert events[-1] == "data: [DONE]"
        deltas = [json.loads(e[len("data: ") :]) for e in events[:-1]]
        text = "".join(d["choices"][0]["delta"].get("content", "") for d in deltas)
        assert text == "Hello world!"

    def test_invalid_body_is_openai_shaped_400(self, live_server):
        base, _ = live_server
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _post(base, "/v1/chat/completions", {"messages": []})
        err = json.load(exc_info.value)
        assert exc_info.value.code == 400
        assert err["error"]["type"] == "invalid_request_error"

    def test_unknown_path_404(self, live_server):
        base, _ = live_server
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(base + "/v1/embeddings", timeout=5)
        assert exc_info.value.code == 404

    def test_stop_sequence_truncates(self, live_server):
        base, _ = live_server
        with _post(
            base,
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}], "stop": " world"},
        ) as resp:
            data = json.load(resp)
        assert data["choices"][0]["message"]["content"] == "Hello"
        assert data["choices"][0]["finish_reason"] == "stop"


class TestErrorBody:
    def test_client_vs_server_type(self):
        assert srv.error_body("x", 400)["error"]["type"] == "invalid_request_error"
        assert srv.error_body("x", 500)["error"]["type"] == "server_error"
