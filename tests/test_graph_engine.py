"""Tests run against the real embedding model, which is downloaded on first use."""

import json
from typing import get_args

import numpy as np
import pytest

from app.agent import Category
from app.graph_engine import FastEmbedder, KnowledgeGraphEngine, SessionManager
from app.seed_data import build_seed_engine


class CountingEmbedder(FastEmbedder):
    """Real embeddings, plus a count of how many documents were embedded."""

    documents_embedded = 0

    def embed_document(self, text):
        self.documents_embedded += 1
        return super().embed_document(text)


@pytest.fixture(scope="session")
def seed():
    return build_seed_engine()


@pytest.fixture
def engine(seed):
    return seed.clone()


def ids(graph):
    return {node["id"] for node in graph["nodes"]}


# -- Nodes and edges --------------------------------------------------------


def test_add_node_stores_fields_and_normalized_embedding():
    engine = KnowledgeGraphEngine()
    node = engine.add_node("n1", "Redis", "Data", "In-memory store", "2025-01-01T00:00:00+00:00")

    assert node == engine.get_node("n1") == {
        "id": "n1",
        "label": "Redis",
        "category": "Data",
        "content": "In-memory store",
        "created_at": "2025-01-01T00:00:00+00:00",
    }
    vector = engine._embeddings["n1"]
    assert vector.shape == (384,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_update_keeps_timestamp_and_only_reembeds_changed_text():
    embedder = CountingEmbedder()
    engine = KnowledgeGraphEngine(embedder)
    created_at = engine.add_node("n1", "Redis", "Data", "In-memory store")["created_at"]

    engine.add_node("n1", "Redis", "Databases", "In-memory store")
    assert embedder.documents_embedded == 1

    updated = engine.add_node("n1", "Redis", "Databases", "Cache with eviction policies")
    assert embedder.documents_embedded == 2
    assert updated["category"] == "Databases"
    assert updated["created_at"] == created_at
    assert len(engine.export_json()["nodes"]) == 1


def test_updated_content_changes_search_results(engine):
    query = "how to bake sourdough bread"
    assert engine.semantic_search(query, top_k=1)[0]["node"]["id"] != "kafka"
    engine.add_node("kafka", "Sourdough", "Cooking", "Baking bread with a fermented starter.")
    assert engine.semantic_search(query, top_k=1)[0]["node"]["id"] == "kafka"


def test_edge_requires_existing_nodes(engine):
    with pytest.raises(KeyError):
        engine.add_edge("rag", "missing", "uses")
    assert "missing" not in ids(engine.export_json())


# -- Semantic search --------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("how do servers agree on a leader when machines crash", "raft"),
        ("stop the model making things up by giving it source documents", "rag"),
        ("prevent one failing service from taking down the others", "circuit-breaker"),
        ("find where a slow request spent its time across services", "observability"),
        ("automatically restart and scale containers", "kubernetes"),
        ("approximate nearest neighbor index", "vector-database"),
    ],
)
def test_semantic_search_ranks_expected_node_first(seed, query, expected):
    assert seed.semantic_search(query)[0]["node"]["id"] == expected


def test_semantic_search_result_shape(seed):
    results = seed.semantic_search("consensus and replication", top_k=3)
    scores = [r["score"] for r in results]

    assert len(results) == 3
    assert scores == sorted(scores, reverse=True)
    assert all(-1.0 <= score <= 1.0 + 1e-5 for score in scores)

    raft = next(r for r in results if r["node"]["id"] == "raft")
    neighbors = {(n["id"], n["relation"], n["direction"]) for n in raft["neighbors"]}
    assert neighbors == {
        ("cap-theorem", "favors_consistency_in", "outgoing"),
        ("kafka", "replicates_metadata_with", "incoming"),
        ("kubernetes", "stores_state_via_etcd", "incoming"),
    }


def test_semantic_search_edge_cases(seed):
    assert KnowledgeGraphEngine().semantic_search("anything") == []
    assert seed.semantic_search("   ") == []
    assert len(seed.semantic_search("systems", top_k=100)) == 17
    with pytest.raises(ValueError):
        seed.semantic_search("systems", top_k=0)


# -- Subgraph and export ----------------------------------------------------


def test_subgraph_respects_depth_in_both_directions(seed):
    assert ids(seed.get_subgraph("observability", depth=0)) == {"observability"}
    assert ids(seed.get_subgraph("observability", depth=1)) == {"observability", "circuit-breaker"}

    two_hops = seed.get_subgraph("observability")
    assert ids(two_hops) == {"observability", "circuit-breaker", "ai-agent"}
    assert {(link["source"], link["target"]) for link in two_hops["links"]} == {
        ("observability", "circuit-breaker"),
        ("ai-agent", "circuit-breaker"),
    }
    with pytest.raises(KeyError):
        seed.get_subgraph("missing")


def test_export_of_seed_graph(seed):
    graph = json.loads(json.dumps(seed.export_json()))

    assert len(graph["nodes"]) == 17
    assert len(graph["links"]) == 22
    for node in graph["nodes"]:
        degree = sum(node["id"] in (link["source"], link["target"]) for link in graph["links"])
        assert node["degree"] == degree > 0
        assert node["val"] == 1 + degree
    # Seed nodes use the same categories as nodes the agent creates.
    assert {node["category"] for node in graph["nodes"]} <= set(get_args(Category))
    # Every node is reachable from any other, so there are no stray islands.
    assert len(seed.get_subgraph("rag", depth=17)["nodes"]) == 17


# -- Sessions ---------------------------------------------------------------


def test_sessions_are_isolated(seed):
    sessions = SessionManager(seed)
    alice, bob = sessions.get_engine("alice"), sessions.get_engine("bob")

    alice.add_node("secret", "Sourdough", "Cooking", "Baking bread with a fermented starter.")
    alice.add_edge("secret", "rag", "unrelated_to")
    alice.add_node("raft", "Raft", "Edited", "Edited content")

    assert sessions.get_engine("alice") is alice
    assert "secret" in ids(alice.export_json())
    assert alice.semantic_search("baking bread", top_k=1)[0]["node"]["id"] == "secret"

    for other in (bob, sessions.get_engine("carol"), seed):
        assert len(other.export_json()["nodes"]) == 17
        assert len(other.export_json()["links"]) == 22
        assert other.get_node("raft")["category"] == "concept"
        assert other.semantic_search("baking bread", top_k=1)[0]["node"]["id"] != "secret"


def test_idle_sessions_expire_and_active_ones_survive(seed):
    now = 0.0
    sessions = SessionManager(seed, ttl_seconds=60, clock=lambda: now)
    idle, active = sessions.get_engine("idle"), sessions.get_engine("active")

    now = 40.0
    assert sessions.get_engine("active") is active
    now = 70.0
    assert sessions.cleanup_expired() == 1
    assert len(sessions) == 1
    assert sessions.get_engine("active") is active
    assert sessions.get_engine("idle") is not idle


def test_reset_gives_the_session_a_fresh_copy(seed):
    sessions = SessionManager(seed)
    engine = sessions.get_engine("alice")
    engine.add_node("secret", "Sourdough", "Cooking", "Baking bread.")

    fresh = sessions.reset("alice")
    assert fresh is not engine
    assert sessions.get_engine("alice") is fresh
    assert "secret" not in ids(fresh.export_json())


def test_least_recently_used_session_is_evicted_at_the_cap(seed):
    sessions = SessionManager(seed, max_sessions=2)
    first, second = sessions.get_engine("first"), sessions.get_engine("second")

    sessions.get_engine("first")  # Now "second" is the least recently used.
    sessions.get_engine("third")
    assert len(sessions) == 2
    assert sessions.get_engine("first") is first
    assert sessions.get_engine("second") is not second
