"""In-memory knowledge graph with local semantic search and per-session isolation."""

from __future__ import annotations

import copy
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

import networkx as nx
import numpy as np

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_TTL_SECONDS = 60 * 60
DEFAULT_MAX_SESSIONS = 1000


class Embedder(Protocol):
    """Turns text into L2-normalized vectors."""

    def embed_document(self, text: str) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _label_key(label: str) -> str:
    """Form used to match labels regardless of case and spacing."""
    return " ".join(label.split()).casefold()


def _normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


class FastEmbedder:
    """Local CPU embeddings. The model is downloaded and loaded on first use."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self._model_name = model_name
        self._model: Any = None
        self._load_lock = threading.Lock()

    def _get_model(self) -> Any:
        with self._load_lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(
                    model_name=self._model_name, providers=["CPUExecutionProvider"]
                )
            return self._model

    def embed_document(self, text: str) -> np.ndarray:
        return _normalize(next(iter(self._get_model().embed([text]))))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(next(iter(self._get_model().query_embed(text))))


# Shared by every engine so the model is held in memory only once.
_default_embedder = FastEmbedder()


class KnowledgeGraphEngine:
    """A directed, labeled knowledge graph whose nodes are semantically searchable.

    Public methods are thread-safe and return plain, JSON-serializable data that
    is detached from the graph's internal state.
    """

    def __init__(self, embedder: Embedder | None = None) -> None:
        self._embedder = embedder or _default_embedder
        self._graph = nx.DiGraph()
        self._embeddings: dict[str, np.ndarray] = {}
        self._lock = threading.RLock()

    # -- Mutation -----------------------------------------------------------

    def add_node(
        self,
        id: str,
        label: str,
        category: str,
        content: str,
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Insert a node, or update it if `id` already exists.

        The embedding is recomputed only when the label or content changes. When
        `created_at` is omitted, an existing node keeps its timestamp and a new
        one gets the current UTC time.
        """
        if not id:
            raise ValueError("Node id must not be empty")

        with self._lock:
            existing = self._graph.nodes.get(id)
            unchanged = (
                existing is not None
                and existing["label"] == label
                and existing["content"] == content
            )
            vector = (
                self._embeddings[id]
                if unchanged
                else self._embedder.embed_document(f"{label}\n{content}")
            )
            if created_at is None:
                created_at = (
                    existing["created_at"]
                    if existing is not None
                    else datetime.now(timezone.utc).isoformat()
                )
            self._graph.add_node(
                id,
                label=label,
                category=category,
                content=content,
                created_at=created_at,
            )
            self._embeddings[id] = vector
            return self._node_dict(id)

    def upsert_by_label(
        self, label: str, category: str, content: str
    ) -> tuple[dict[str, Any], bool]:
        """Update the node with this label, or create one with a generated id.

        Returns the node and whether it was created. An existing node keeps its
        id and the original spelling of its label.
        """
        label = " ".join(label.split())
        if not label:
            raise ValueError("Node label must not be empty")
        with self._lock:
            node_id = self.find_by_label(label)
            if node_id is not None:
                existing_label = self._graph.nodes[node_id]["label"]
                return self.add_node(node_id, existing_label, category, content), False

            # Different labels can share a slug ("C++" and "C#"), so add a suffix.
            slug = re.sub(r"[^a-z0-9]+", "-", label.lower()).strip("-") or "node"
            node_id, suffix = slug, 2
            while node_id in self._graph:
                node_id, suffix = f"{slug}-{suffix}", suffix + 1
            return self.add_node(node_id, label, category, content), True

    def add_edge(self, source: str, target: str, relation: str) -> dict[str, str]:
        """Add a directed edge between two existing nodes.

        A pair of nodes holds one relation per direction; adding the same pair
        again replaces the relation.
        """
        with self._lock:
            # networkx would otherwise silently create attribute-less nodes.
            self._require_node(source)
            self._require_node(target)
            if source == target:
                raise ValueError(f"Self-referencing edge on node {source!r}")
            self._graph.add_edge(source, target, relation=relation)
            return {"source": source, "target": target, "relation": relation}

    # -- Queries ------------------------------------------------------------

    def get_node(self, node_id: str) -> dict[str, Any]:
        with self._lock:
            self._require_node(node_id)
            return self._node_dict(node_id)

    def find_by_label(self, label: str) -> str | None:
        """Return the id of the node with this label, ignoring case and spacing."""
        key = _label_key(label)
        with self._lock:
            for node_id, data in self._graph.nodes(data=True):
                if _label_key(data["label"]) == key:
                    return node_id
        return None

    def semantic_search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return the `top_k` nodes most similar to `query`, best first.

        Each result is `{"node", "score", "neighbors"}`, where `score` is the
        cosine similarity and `neighbors` are the nodes one hop away in either
        direction.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not query.strip():
            return []

        query_vector = self._embedder.embed_query(query)
        with self._lock:
            if not self._embeddings:
                return []
            ids = list(self._embeddings)
            # Vectors are normalized, so the dot product is the cosine similarity.
            scores = np.stack([self._embeddings[i] for i in ids]) @ query_vector
            best = np.argsort(-scores, kind="stable")[:top_k]
            return [
                {
                    "node": self._node_dict(ids[i]),
                    "score": float(scores[i]),
                    "neighbors": self._neighbors(ids[i]),
                }
                for i in best
            ]

    def get_subgraph(self, node_id: str, depth: int = 2) -> dict[str, Any]:
        """Export the nodes within `depth` hops of `node_id`, ignoring direction."""
        if depth < 0:
            raise ValueError("depth must not be negative")
        with self._lock:
            self._require_node(node_id)
            hops = nx.single_source_shortest_path_length(
                self._graph.to_undirected(as_view=True), node_id, cutoff=depth
            )
            return self._export(self._graph.subgraph(hops))

    def export_json(self) -> dict[str, Any]:
        """Export the whole graph as `{"nodes": [...], "links": [...]}`."""
        with self._lock:
            return self._export(self._graph)

    def clone(self) -> KnowledgeGraphEngine:
        """Return an independent deep copy that shares only the embedding model."""
        with self._lock:
            other = KnowledgeGraphEngine(self._embedder)
            other._graph = copy.deepcopy(self._graph)
            other._embeddings = copy.deepcopy(self._embeddings)
            return other

    # -- Helpers (callers hold the lock) --------------------------------------

    def _require_node(self, node_id: str) -> None:
        if node_id not in self._graph:
            raise KeyError(f"Unknown node: {node_id!r}")

    def _node_dict(self, node_id: str) -> dict[str, Any]:
        return {"id": node_id, **self._graph.nodes[node_id]}

    def _neighbors(self, node_id: str) -> list[dict[str, Any]]:
        outgoing = [
            (target, data["relation"], "outgoing")
            for _, target, data in self._graph.out_edges(node_id, data=True)
        ]
        incoming = [
            (source, data["relation"], "incoming")
            for source, _, data in self._graph.in_edges(node_id, data=True)
        ]
        return [
            {**self._node_dict(other), "relation": relation, "direction": direction}
            for other, relation, direction in outgoing + incoming
        ]

    def _export(self, graph: nx.DiGraph) -> dict[str, Any]:
        nodes = []
        for node_id in graph.nodes:
            # Degree comes from the full graph so that a node keeps the same size
            # in subgraph views. `val` is force-graph's default size field.
            degree = self._graph.degree(node_id)
            nodes.append({**self._node_dict(node_id), "degree": degree, "val": 1 + degree})
        links = [
            {"source": source, "target": target, "relation": data["relation"]}
            for source, target, data in graph.edges(data=True)
        ]
        return {"nodes": nodes, "links": links}


@dataclass
class _Session:
    engine: KnowledgeGraphEngine
    last_access: float


class SessionManager:
    """Gives each session its own copy of a seed graph, dropped after `ttl_seconds` idle.

    Expired sessions are swept on every `get_engine` call; `cleanup_expired` can
    also be called on a timer to free memory while there is no traffic. Once
    `max_sessions` exist, a new session evicts the least recently used one.
    """

    def __init__(
        self,
        seed_engine: KnowledgeGraphEngine,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        max_sessions: int = DEFAULT_MAX_SESSIONS,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_sessions < 1:
            raise ValueError("max_sessions must be at least 1")
        # Copied so later changes to the caller's engine don't reach new sessions.
        self._seed = seed_engine.clone()
        self._ttl = ttl_seconds
        self._clock = clock
        self._max_sessions = max_sessions
        # Ordered from least to most recently used.
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    def get_engine(self, session_id: str) -> KnowledgeGraphEngine:
        """Return the session's engine, creating it if new, and reset its idle timer."""
        if not session_id:
            raise ValueError("session_id must not be empty")
        with self._lock:
            now = self._clock()
            self._sweep(now)
            session = self._sessions.pop(session_id, None) or self._new_session(now)
            session.last_access = now
            self._sessions[session_id] = session
            return session.engine

    def reset(self, session_id: str) -> KnowledgeGraphEngine:
        """Replace the session's graph with a fresh copy of the seed and return it."""
        if not session_id:
            raise ValueError("session_id must not be empty")
        with self._lock:
            now = self._clock()
            self._sweep(now)
            self._sessions.pop(session_id, None)
            session = self._new_session(now)
            self._sessions[session_id] = session
            return session.engine

    def _new_session(self, now: float) -> _Session:
        while len(self._sessions) >= self._max_sessions:
            del self._sessions[next(iter(self._sessions))]
        return _Session(self._seed.clone(), now)

    def cleanup_expired(self) -> int:
        """Drop idle sessions and return how many were removed."""
        with self._lock:
            return self._sweep(self._clock())

    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def _sweep(self, now: float) -> int:
        expired = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_access >= self._ttl
        ]
        for session_id in expired:
            del self._sessions[session_id]
        return len(expired)
