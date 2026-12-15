"""Default "AI & Distributed Systems Architecture" knowledge vault."""

from __future__ import annotations

from app.graph_engine import Embedder, KnowledgeGraphEngine

SEED_NODES: list[dict[str, str]] = [
    {
        "id": "transformer",
        "label": "Transformer Architecture",
        "category": "concept",
        "content": (
            "Neural network built from stacked self-attention and feed-forward layers. "
            "Attention lets every token weigh every other token in parallel, which replaced "
            "recurrence and made large-scale language model training practical."
        ),
        "created_at": "2025-01-08T09:15:00+00:00",
    },
    {
        "id": "llm-inference",
        "label": "LLM Inference Serving",
        "category": "system",
        "content": (
            "Serving language models at scale means managing GPU memory and latency. "
            "Continuous batching raises throughput, while the KV cache stores past attention "
            "keys and values so each new token avoids recomputing the whole prompt."
        ),
        "created_at": "2025-01-15T14:30:00+00:00",
    },
    {
        "id": "embeddings",
        "label": "Text Embeddings",
        "category": "concept",
        "content": (
            "Dense numeric vectors that place texts with similar meaning close together. "
            "Compared using cosine similarity, they power semantic search, clustering and "
            "deduplication. Small models such as bge-small run well on a CPU."
        ),
        "created_at": "2025-01-22T10:05:00+00:00",
    },
    {
        "id": "vector-database",
        "label": "Vector Database",
        "category": "system",
        "content": (
            "Stores high-dimensional vectors and answers approximate nearest neighbor queries. "
            "Index structures such as HNSW and IVF trade a little recall for much lower latency "
            "than brute-force scanning."
        ),
        "created_at": "2025-02-03T16:40:00+00:00",
    },
    {
        "id": "rag",
        "label": "Retrieval-Augmented Generation",
        "category": "concept",
        "content": (
            "Fetches relevant documents at question time and adds them to the model's prompt. "
            "Grounding answers in retrieved sources reduces hallucinations and keeps knowledge "
            "current without retraining."
        ),
        "created_at": "2025-02-11T11:20:00+00:00",
    },
    {
        "id": "knowledge-graph",
        "label": "Knowledge Graph",
        "category": "concept",
        "content": (
            "Represents facts as entities joined by typed relationships. Traversing the edges "
            "answers multi-hop questions and exposes explicit context that similarity search "
            "alone would miss."
        ),
        "created_at": "2025-02-19T13:00:00+00:00",
    },
    {
        "id": "ai-agent",
        "label": "AI Agent Orchestration",
        "category": "system",
        "content": (
            "A language model running in a loop that plans, calls tools, observes the results "
            "and decides what to do next. Reliable agents need bounded steps, memory, and "
            "safe retries around every tool call."
        ),
        "created_at": "2025-03-04T09:45:00+00:00",
    },
    {
        "id": "cap-theorem",
        "label": "CAP Theorem",
        "category": "concept",
        "content": (
            "During a network partition, a distributed data store must choose between "
            "consistency and availability. Without a partition, the practical trade-off is "
            "between consistency and latency, as PACELC describes."
        ),
        "created_at": "2025-03-12T15:10:00+00:00",
    },
    {
        "id": "raft",
        "label": "Raft Consensus",
        "category": "concept",
        "content": (
            "Keeps a replicated log identical across servers by electing a leader and "
            "committing entries once a majority acknowledges them. A five-node cluster keeps "
            "working after two machines crash."
        ),
        "created_at": "2025-03-20T10:30:00+00:00",
    },
    {
        "id": "kafka",
        "label": "Apache Kafka",
        "category": "system",
        "content": (
            "Distributed event streaming platform built on partitioned, replicated, append-only "
            "logs. Producers and consumers are decoupled, and consumers track offsets so they "
            "can replay past messages."
        ),
        "created_at": "2025-04-02T12:25:00+00:00",
    },
    {
        "id": "event-driven",
        "label": "Event-Driven Architecture",
        "category": "concept",
        "content": (
            "Services communicate by publishing and reacting to events instead of calling each "
            "other directly. This loosens coupling and absorbs traffic spikes, at the cost of "
            "eventual consistency and harder debugging."
        ),
        "created_at": "2025-04-10T08:50:00+00:00",
    },
    {
        "id": "kubernetes",
        "label": "Kubernetes",
        "category": "system",
        "content": (
            "Container orchestrator that continuously reconciles the cluster toward a declared "
            "state. It schedules pods, restarts failed workloads, rolls out new versions and "
            "autoscales based on demand."
        ),
        "created_at": "2025-04-23T17:05:00+00:00",
    },
    {
        "id": "circuit-breaker",
        "label": "Circuit Breaker Pattern",
        "category": "concept",
        "content": (
            "Stops calling a dependency once its failures cross a threshold, then probes for "
            "recovery after a cooldown. Failing fast prevents one unhealthy service from causing "
            "cascading outages."
        ),
        "created_at": "2025-05-06T11:55:00+00:00",
    },
    {
        "id": "observability",
        "label": "Distributed Tracing & Observability",
        "category": "system",
        "content": (
            "Combines metrics, logs and traces to explain what a system is doing. A trace "
            "follows one request across service boundaries, showing where time was spent and "
            "which hop failed. OpenTelemetry is the common standard."
        ),
        "created_at": "2025-05-14T14:15:00+00:00",
    },
    {
        "id": "ashish-vaswani",
        "label": "Ashish Vaswani",
        "category": "person",
        "content": (
            "Lead author of the 2017 paper \"Attention Is All You Need\", written with colleagues "
            "at Google Brain and Google Research, which introduced the Transformer architecture."
        ),
        "created_at": "2025-05-21T10:40:00+00:00",
    },
    {
        "id": "hybrid-retrieval-tradeoff",
        "label": "Hybrid Retrieval Precision Tradeoff",
        "category": "insight",
        "content": (
            "Vector search alone misses exact terms such as product codes, error messages and "
            "names. Combining it with keyword search fixes those misses, but the merged results "
            "need reranking to stay precise, which adds latency to every query."
        ),
        "created_at": "2025-06-03T16:20:00+00:00",
    },
    {
        "id": "benchmark-reranker-latency",
        "label": "Benchmark Reranker Latency",
        "category": "task",
        "content": (
            "Measure p50 and p95 latency of a cross-encoder reranker over the top 50 retrieved "
            "passages on the inference cluster, and decide whether it fits the response-time "
            "budget."
        ),
        "created_at": "2025-06-10T09:30:00+00:00",
    },
]

# (source, target, relation)
SEED_EDGES: list[tuple[str, str, str]] = [
    ("llm-inference", "transformer", "serves"),
    ("embeddings", "transformer", "produced_by"),
    ("vector-database", "embeddings", "indexes"),
    ("rag", "vector-database", "retrieves_from"),
    ("rag", "embeddings", "encodes_queries_with"),
    ("rag", "llm-inference", "generates_with"),
    ("rag", "knowledge-graph", "enriched_by"),
    ("ai-agent", "rag", "uses_as_tool"),
    ("ai-agent", "llm-inference", "reasons_with"),
    ("ai-agent", "circuit-breaker", "protected_by"),
    ("ai-agent", "event-driven", "coordinates_through"),
    ("vector-database", "cap-theorem", "constrained_by"),
    ("raft", "cap-theorem", "favors_consistency_in"),
    ("kafka", "raft", "replicates_metadata_with"),
    ("event-driven", "kafka", "implemented_with"),
    ("kubernetes", "raft", "stores_state_via_etcd"),
    ("kubernetes", "llm-inference", "schedules"),
    ("observability", "circuit-breaker", "monitors"),
    ("ashish-vaswani", "transformer", "introduced"),
    ("hybrid-retrieval-tradeoff", "rag", "improves_recall_of"),
    ("hybrid-retrieval-tradeoff", "vector-database", "complements"),
    ("benchmark-reranker-latency", "llm-inference", "measures_latency_budget_of"),
]


def build_seed_engine(embedder: Embedder | None = None) -> KnowledgeGraphEngine:
    """Build a new engine populated with the default vault."""
    engine = KnowledgeGraphEngine(embedder)
    for node in SEED_NODES:
        engine.add_node(**node)
    for source, target, relation in SEED_EDGES:
        engine.add_edge(source, target, relation)
    return engine
