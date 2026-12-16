"""API tests: Gemini is scripted, while the graph and embeddings are real."""

import json

import pytest
from fastapi.testclient import TestClient

from app.agent import ExtractedGraph
from app.graph_engine import SessionManager
from app.main import create_app
from app.seed_data import build_seed_engine
from tests.fakes import FakeGemini, api_error, call, text

SESSION = "session-a1"
OTHER_SESSION = "session-b2"

EXTRACTION = ExtractedGraph.model_validate(
    {
        "entities": [
            {"label": "Saga Pattern", "category": "concept", "content": "Distributed transactions."},
            {"label": "Apache Kafka", "category": "system", "content": "Ignored: already exists."},
        ],
        "relationships": [
            {"source_label": "Saga Pattern", "target_label": "Apache Kafka", "relation": "uses"}
        ],
    }
)


@pytest.fixture(scope="session")
def seed():
    return build_seed_engine()


@pytest.fixture
def gemini(monkeypatch):
    """Replaces the Gemini client and records the API key each request used."""
    fake = FakeGemini(extraction=EXTRACTION)
    fake.keys = []

    def client(*, api_key, **kwargs):
        fake.keys.append(api_key)
        return fake

    monkeypatch.setattr("app.agent.genai.Client", client)
    monkeypatch.setenv("GEMINI_API_KEY", "server-key")
    return fake


def make_client(seed, rate_limit="100/hour"):
    return TestClient(create_app(SessionManager(seed), rate_limit=rate_limit))


@pytest.fixture
def client(seed, gemini):
    return make_client(seed)


def get_graph(client, session_id=SESSION):
    response = client.get("/api/graph", params={"session_id": session_id})
    assert response.status_code == 200
    return response.json()


def chat(client, message="hi", headers=None, **body):
    """Post a chat message and return the response with its decoded SSE events."""
    response = client.post(
        "/api/chat", json={"session_id": SESSION, "message": message, **body}, headers=headers
    )
    events = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.split("\n\n")
        if line.startswith("data: ")
    ]
    return response, events


def ingest_json(client, headers=None, **overrides):
    body = {"session_id": SESSION, "title": "Notes", "text": "Sagas run on Kafka.", **overrides}
    return client.post("/api/ingest", json=body, headers=headers)


def upload(client, filename, content, **fields):
    return client.post(
        "/api/ingest",
        data={"session_id": SESSION, **fields},
        files={"file": (filename, content, "text/plain")},
    )


# -- Static and health --------------------------------------------------------------


def test_index_serves_the_frontend(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>Jarvis Knowledge Agent</title>" in response.text


@pytest.mark.parametrize(("key", "configured"), [("server-key", True), ("  ", False)])
def test_health_reports_default_key(client, monkeypatch, key, configured):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    response = client.get("/api/health")
    assert response.json() == {"status": "ok", "default_api_key_configured": configured}


# -- Graph and reset ----------------------------------------------------------------


def test_graph_returns_the_seed_vault(client):
    graph = get_graph(client)
    assert len(graph["nodes"]) == 17
    assert len(graph["links"]) == 22
    assert set(graph["nodes"][0]) == {
        "id", "label", "category", "content", "created_at", "degree", "val",
    }  # fmt: skip


@pytest.mark.parametrize("session_id", ["short", "has spaces in it", "x" * 65, "../../etc"])
def test_invalid_session_ids_are_rejected(client, session_id):
    assert client.get("/api/graph", params={"session_id": session_id}).status_code == 422
    assert client.post("/api/reset", json={"session_id": session_id}).status_code == 422


def test_reset_restores_the_seed_vault(client):
    assert ingest_json(client).status_code == 200
    assert len(get_graph(client)["nodes"]) == 18

    response = client.post("/api/reset", json={"session_id": SESSION})
    assert response.status_code == 200
    assert len(response.json()["nodes"]) == 17
    assert get_graph(client) == response.json()


# -- Chat -----------------------------------------------------------------------------


def test_chat_streams_agent_events_as_sse(client, gemini):
    gemini.turns = [
        [text("Searching", thought=True), call("search_knowledge_graph", query="leader election")],
        [call("create_or_update_node", label="Paxos", category="concept", content="Consensus.")],
        [text("Raft elects a leader.")],
    ]
    response, events = chat(client, "how do servers elect a leader?")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    assert [event["type"] for event in events] == [
        "thought", "tool_start", "tool_end", "tool_start", "tool_end", "text", "done",
    ]  # fmt: skip
    assert events[2]["focus_node_ids"][0] == "raft"
    assert events[-1]["graph_mutated"] is True
    assert gemini.keys == ["server-key"]

    # The change is visible to later requests in the same session only.
    assert "paxos" in {node["id"] for node in get_graph(client)["nodes"]}
    assert len(get_graph(client, OTHER_SESSION)["nodes"]) == 17


def test_chat_sends_history_to_the_model(client, gemini):
    gemini.turns = [[text("ok")]]
    history = [{"role": "user", "text": "a"}, {"role": "assistant", "text": "b"}]
    chat(client, "c", history=history)
    assert [c.parts[0].text for c in gemini.requests[0].contents] == ["a", "b", "c"]


def test_custom_key_header_overrides_the_server_key(client, gemini):
    gemini.turns = [[text("ok")]]
    chat(client, headers={"X-Custom-Api-Key": " visitor-key "})
    assert gemini.keys == ["visitor-key"]


def test_chat_without_any_key_is_unauthorized(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    response, events = chat(client)
    assert response.status_code == 401
    assert "your own key" in response.json()["detail"]


def test_gemini_quota_error_during_chat_arrives_as_an_event(client, gemini):
    gemini.turns = [api_error(429, "Resource exhausted")]
    _, events = chat(client)
    assert [event["type"] for event in events] == ["error", "done"]
    assert "quota" in events[0]["message"]


@pytest.mark.parametrize(
    "body",
    [
        {"message": ""},
        {"message": "x" * 8_001},
        {"message": "hi", "unexpected": True},
        {"message": 42},
        {"message": "hi", "history": [{"role": "system", "text": "x"}]},
        {"message": "hi", "session_id": "bad id"},
    ],
)
def test_invalid_chat_requests_are_rejected(client, gemini, body):
    response = client.post("/api/chat", json={"session_id": SESSION, **body})
    assert response.status_code == 422
    assert gemini.requests == []


# -- Ingest ---------------------------------------------------------------------------


def test_ingest_json_skips_the_chat_loop(client, gemini):
    response = ingest_json(client, text="Sagas coordinate transactions over Kafka.")

    assert response.status_code == 200
    body = response.json()
    assert body["focus_node_ids"] == ["saga-pattern", "kafka"]
    assert body["activated_node_ids"] == ["saga-pattern", "kafka"]
    assert body["summary"] == "Added 1 nodes and 1 links"
    assert len(body["graph"]["nodes"]) == 18
    assert {"source": "saga-pattern", "target": "kafka", "relation": "uses"} in body["graph"]["links"]
    assert gemini.requests == []
    [request] = gemini.extraction_requests
    assert request.endswith("Document title: Notes\n\nDocument:\nSagas coordinate transactions over Kafka.")


@pytest.mark.parametrize("filename", ["notes.md", "NOTES.TXT"])
def test_ingest_file_upload(client, gemini, filename):
    response = upload(client, filename, "﻿Sagas run on Kafka.".encode())
    assert response.status_code == 200
    stem = filename.split(".")[0]
    [request] = gemini.extraction_requests
    assert request.endswith(f"Document title: {stem}\n\nDocument:\nSagas run on Kafka.")


def test_ingest_upload_uses_given_title(client, gemini):
    upload(client, "notes.md", b"Text", title="Architecture review")
    assert "Document title: Architecture review\n" in gemini.extraction_requests[0]


@pytest.mark.parametrize(
    ("make_request", "status"),
    [
        (lambda c: upload(c, "notes.pdf", b"%PDF"), 415),
        (lambda c: upload(c, "notes.txt", b"\xff\xfe\x00bad"), 415),
        (lambda c: upload(c, "notes.txt", b"x" * (1024 * 1024 + 1)), 413),
        (lambda c: upload(c, "notes.txt", b""), 422),
        (lambda c: c.post("/api/ingest", data={"session_id": SESSION}, files={"other": ("a.txt", b"x")}), 422),
        (lambda c: c.post("/api/ingest", data={"session_id": SESSION, "text": "x"}), 415),
        (lambda c: c.post("/api/ingest", content=b"text", headers={"content-type": "text/plain"}), 415),
        (lambda c: ingest_json(c, text=""), 422),
        (lambda c: ingest_json(c, text="x" * 100_001), 422),
        (lambda c: ingest_json(c, extra="field"), 422),
        (lambda c: c.post("/api/ingest", content=b"{not json", headers={"content-type": "application/json"}), 422),
    ],
)
def test_invalid_ingest_requests_are_rejected(client, gemini, make_request, status):
    response = make_request(client)
    assert response.status_code == status, response.text
    assert gemini.extraction_requests == []
    assert len(get_graph(client)["nodes"]) == 17


@pytest.mark.parametrize(
    ("error", "status", "message"),
    [
        (api_error(429, "Resource exhausted"), 429, "quota"),
        (api_error(400, "API key not valid. Please pass a valid API key."), 401, "API key"),
        (api_error(404, "models/x is not found"), 502, "not available"),
        (ConnectionError("network down"), 502, "Try again"),
    ],
)
def test_gemini_errors_during_ingest_become_http_errors(client, gemini, error, status, message):
    gemini.extraction = error
    response = ingest_json(client)
    assert response.status_code == status
    assert message in response.json()["detail"]
    assert "network down" not in response.text


def test_ingest_with_nothing_extracted_is_unprocessable(client, gemini):
    gemini.extraction = ExtractedGraph(entities=[], relationships=[])
    response = ingest_json(client)
    assert response.status_code == 422
    assert "Could not extract" in response.json()["detail"]


# -- Rate limiting --------------------------------------------------------------------


def test_default_key_is_rate_limited_per_endpoint(seed, gemini):
    client = make_client(seed, rate_limit="2/hour")
    gemini.turns = [[text("ok")], [text("ok")]]
    assert [chat(client)[0].status_code for _ in range(3)] == [200, 200, 429]

    response = chat(client)[0]
    assert "2 per 1 hour" in response.json()["detail"]
    assert "your own Gemini API key" in response.json()["detail"]

    assert [ingest_json(client).status_code for _ in range(3)] == [200, 200, 429]


def test_own_key_bypasses_the_rate_limit(seed, gemini):
    client = make_client(seed, rate_limit="1/hour")
    gemini.turns = [[text("ok")] for _ in range(3)]

    assert chat(client)[0].status_code == 200
    assert chat(client)[0].status_code == 429
    own_key = {"X-Custom-Api-Key": "visitor-key"}
    assert [chat(client, headers=own_key)[0].status_code for _ in range(2)] == [200, 200]
    assert ingest_json(client, headers=own_key).status_code == 200
    # A blank header doesn't count as bringing your own key.
    assert chat(client, headers={"X-Custom-Api-Key": "  "})[0].status_code == 429


def test_cors_allows_configured_origins(seed, gemini, monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", "https://jarvis.example")
    client = make_client(seed)
    headers = {
        "Origin": "https://jarvis.example",
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-custom-api-key",
    }
    allowed = client.options("/api/chat", headers=headers)
    assert allowed.headers["access-control-allow-origin"] == "https://jarvis.example"

    blocked = client.options("/api/chat", headers={**headers, "Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in blocked.headers
