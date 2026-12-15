"""Agent tests: Gemini is scripted, while the graph and embeddings are real."""

import asyncio
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from app.agent import ExtractedGraph, JarvisAgent, MissingAPIKeyError
from app.seed_data import build_seed_engine


@pytest.fixture(scope="session")
def seed():
    return build_seed_engine()


@pytest.fixture
def engine(seed):
    return seed.clone()


class FakeGemini:
    """Replays one scripted list of parts (or exception) per streamed call."""

    def __init__(self, *turns, extraction=None):
        self.turns = list(turns)
        self.extraction = extraction
        self.requests = []
        self.aio = SimpleNamespace(models=self)

    async def generate_content_stream(self, *, model, contents, config):
        self.requests.append(SimpleNamespace(model=model, contents=list(contents), config=config))
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn

        async def stream():
            for part in turn:
                content = types.Content(role="model", parts=[part])
                yield types.GenerateContentResponse(candidates=[types.Candidate(content=content)])

        return stream()

    async def generate_content(self, *, model, contents, config):
        return SimpleNamespace(parsed=self.extraction)


def text(value, thought=None):
    return types.Part(text=value, thought=thought)


def call(name, signature=None, **args):
    return types.Part(
        function_call=types.FunctionCall(name=name, args=args), thought_signature=signature
    )


def run(engine, gemini, message="hi", **kwargs):
    async def collect():
        return [event async for event in JarvisAgent(engine, client=gemini).run(message, **kwargs)]

    return asyncio.run(collect())


def of_type(events, kind):
    return [event for event in events if event["type"] == kind]


def api_error(code, message):
    return errors.ClientError(code, {"error": {"code": code, "message": message}})


def test_search_streams_events_in_order_and_activates_nodes(engine):
    gemini = FakeGemini(
        [
            text("Looking it up", thought=True),
            call("search_knowledge_graph", b"sig", query="leader election"),
        ],
        [text("Raft "), text("elects a leader.")],
    )
    events = run(engine, gemini)

    kinds = [event["type"] for event in events]
    assert kinds == ["thought", "tool_start", "tool_end", "text", "text", "done"]
    end, done = events[2], events[-1]
    assert events[1]["call_id"] == end["call_id"]
    assert end["ok"] and end["focus_node_ids"][0] == "raft"
    assert len(end["focus_node_ids"]) == 3
    assert {"cap-theorem", "kafka", "kubernetes"} <= set(end["activated_node_ids"])
    assert done["activated_node_ids"] == end["activated_node_ids"]
    assert done["graph_mutated"] is False
    assert done["graph_delta"] == {"nodes": [], "links": []}

    # The model's turn, including its thought signature, goes back with the tool result.
    model_turn, tool_turn = gemini.requests[1].contents[-2:]
    assert model_turn.parts[1].thought_signature == b"sig"
    response = tool_turn.parts[0].function_response.response
    assert response["matches"][0]["label"] == "Raft Consensus"


def test_create_then_link_reports_delta_with_updated_degrees(engine):
    link = {"source_label": "paxos", "target_label": "Raft Consensus", "relation": "Inspired By"}
    gemini = FakeGemini(
        [call("create_or_update_node", label="Paxos", category="concept", content="Consensus.")],
        [call("link_nodes", **link)],
        [text("Done.")],
    )
    done = run(engine, gemini)[-1]

    assert done["graph_mutated"] is True
    assert done["activated_node_ids"] == ["paxos", "raft"]
    assert done["graph_delta"]["links"] == [
        {"source": "paxos", "target": "raft", "relation": "inspired_by"}
    ]
    exported = {node["id"]: node for node in engine.export_json()["nodes"]}
    assert done["graph_delta"]["nodes"] == [exported["paxos"], exported["raft"]]


def test_labels_match_existing_nodes_and_never_collide(engine):
    node, created = engine.upsert_by_label("  apache   KAFKA ", "system", "New content")
    assert (node["id"], node["label"], created) == ("kafka", "Apache Kafka", False)

    first, _ = engine.upsert_by_label("C++", "concept", "A language")
    second, created = engine.upsert_by_label("C#", "concept", "Another language")
    assert created and first["id"] != second["id"]


@pytest.mark.parametrize(
    "bad_call",
    [
        call("link_nodes", source_label="Nope", target_label="Apache Kafka", relation="uses"),
        call("link_nodes", source_label="Apache Kafka", target_label="Apache Kafka", relation="is"),
        call("create_or_update_node", label="X", category="planet", content="Y"),
        call("search_knowledge_graph"),
        call("delete_everything"),
    ],
)
def test_bad_tool_calls_are_reported_to_the_model(engine, bad_call):
    before = engine.export_json()
    gemini = FakeGemini([bad_call], [text("Sorry.")])
    events = run(engine, gemini)

    assert of_type(events, "tool_end")[0]["ok"] is False
    assert "error" in gemini.requests[1].contents[-1].parts[0].function_response.response
    assert of_type(events, "error") == []
    assert events[-1]["graph_mutated"] is False
    assert engine.export_json() == before


def test_ingest_caps_entities_reuses_nodes_and_skips_unknown_links(engine):
    entities = [{"label": "Apache Kafka", "category": "system", "content": "OVERWRITE"}]
    entities += [{"label": f"New {i}", "category": "concept", "content": f"c{i}"} for i in range(6)]
    extraction = ExtractedGraph.model_validate(
        {
            "entities": entities,
            "relationships": [
                {"source_label": "New 0", "target_label": "Apache Kafka", "relation": "uses"},
                {"source_label": "New 0", "target_label": "New 5", "relation": "uses"},
                {"source_label": "New 0", "target_label": "Raft Consensus", "relation": "uses"},
            ],
        }
    )
    gemini = FakeGemini(
        [call("ingest_raw_text", title="Notes", text="...")],
        [text("Saved.")],
        extraction=extraction,
    )
    done = run(engine, gemini)[-1]

    graph = engine.export_json()
    assert len(graph["nodes"]) == 14 + 4
    assert len(graph["links"]) == 18 + 1
    assert engine.get_node("kafka")["content"] != "OVERWRITE"
    assert done["graph_mutated"] is True
    assert done["graph_delta"]["links"] == [
        {"source": "new-0", "target": "kafka", "relation": "uses"}
    ]


def test_stops_after_four_tool_turns_and_still_answers(engine):
    searches = [[call("search_knowledge_graph", query="kafka")] for _ in range(4)]
    gemini = FakeGemini(*searches, [text("Final answer.")])
    events = run(engine, gemini)

    assert len(of_type(events, "tool_end")) == 4
    assert of_type(events, "text")[0]["text"] == "Final answer."
    modes = [r.config.tool_config.function_calling_config.mode.value for r in gemini.requests]
    assert modes == ["AUTO"] * 4 + ["NONE"]


def test_failure_after_a_change_still_reports_the_change(engine):
    gemini = FakeGemini(
        [call("create_or_update_node", label="Paxos", category="concept", content="Consensus.")],
        api_error(429, "quota exceeded"),
    )
    events = run(engine, gemini)

    assert "quota" in events[-2]["message"]
    assert events[-1]["type"] == "done"
    assert events[-1]["graph_mutated"] is True
    assert [node["id"] for node in events[-1]["graph_delta"]["nodes"]] == ["paxos"]


def test_empty_answer_is_an_error(engine):
    assert [event["type"] for event in run(engine, FakeGemini([]))] == ["error", "done"]


def test_history_is_sent_before_the_message(engine):
    gemini = FakeGemini([text("ok")])
    history = [{"role": "user", "text": "a"}, {"role": "assistant", "text": "b"}]
    run(engine, gemini, "c", history=history)
    sent = [(c.role, c.parts[0].text) for c in gemini.requests[0].contents]
    assert sent == [("user", "a"), ("model", "b"), ("user", "c")]


def test_api_key_and_model_resolution(engine, monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(MissingAPIKeyError):
        JarvisAgent(engine, api_key="  ")

    used = []
    monkeypatch.setattr("app.agent.genai.Client", lambda **kwargs: used.append(kwargs["api_key"]))
    monkeypatch.setenv("GEMINI_API_KEY", "from-env")
    assert JarvisAgent(engine)._model == "gemini-2.5-flash"
    JarvisAgent(engine, api_key="from-user")
    assert used == ["from-env", "from-user"]
