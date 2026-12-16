"""HTTP API and frontend for Jarvis.

Run with: uvicorn app.main:app
Behind a reverse proxy, add --proxy-headers so rate limits apply per visitor
rather than to the proxy's address.
"""

# No `from __future__ import annotations` here: slowapi's decorator hides this
# module's globals, so older FastAPI versions can't resolve string annotations
# on rate-limited endpoints and reject every request with "Field required".

import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from google.genai import errors
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from slowapi import Limiter
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.datastructures import UploadFile

from app.agent import JarvisAgent, MissingAPIKeyError, describe_error, is_key_error
from app.graph_engine import KnowledgeGraphEngine, SessionManager
from app.seed_data import build_seed_engine

load_dotenv()

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
API_KEY_HEADER = "X-Custom-Api-Key"
DEFAULT_RATE_LIMIT = "15/hour"

SESSION_ID_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"
MAX_MESSAGE_CHARS = 8_000
MAX_HISTORY_TURNS = 20
MAX_TITLE_CHARS = 200
MAX_INGEST_CHARS = 100_000
MAX_UPLOAD_BYTES = 1024 * 1024
UPLOAD_EXTENSIONS = {".md", ".txt"}

SessionId = Annotated[str, Field(pattern=SESSION_ID_PATTERN)]


# -- Request and response models -----------------------------------------------


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class SessionRequest(StrictModel):
    session_id: SessionId


class ChatTurn(StrictModel):
    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(SessionRequest):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS)


class IngestRequest(SessionRequest):
    title: str = Field(min_length=1, max_length=MAX_TITLE_CHARS)
    text: str = Field(min_length=1, max_length=MAX_INGEST_CHARS)


class GraphNode(BaseModel):
    id: str
    label: str
    category: str
    content: str
    created_at: str
    degree: int
    val: int


class GraphLink(BaseModel):
    source: str
    target: str
    relation: str


class Graph(BaseModel):
    nodes: list[GraphNode]
    links: list[GraphLink]


class IngestResponse(BaseModel):
    graph: Graph
    activated_node_ids: list[str]
    focus_node_ids: list[str]
    summary: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    default_api_key_configured: bool


# -- Helpers ------------------------------------------------------------------------


def _uses_own_key(request: Request) -> bool:
    return bool(request.headers.get(API_KEY_HEADER, "").strip())


def _build_agent(engine: KnowledgeGraphEngine, api_key: str | None) -> JarvisAgent:
    try:
        return JarvisAgent(engine, api_key=api_key)
    except MissingAPIKeyError:
        raise HTTPException(
            401, "This server has no Gemini API key. Add your own key to continue."
        ) from None


def _gemini_http_error(exc: Exception) -> HTTPException:
    message = describe_error(exc)
    if isinstance(exc, errors.APIError):
        if exc.code == 429:
            return HTTPException(429, message)
        if is_key_error(exc):
            return HTTPException(401, message)
    return HTTPException(502, message)


def _rate_limited(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "detail": (
                f"The shared API key allows {exc.detail} per visitor. "
                "Add your own Gemini API key to keep going."
            )
        },
    )


async def _read_ingest_request(request: Request) -> IngestRequest:
    """Parse either a JSON body or a multipart upload of a .md or .txt file."""
    content_type = request.headers.get("content-type", "")
    try:
        if content_type.startswith("application/json"):
            return IngestRequest.model_validate_json(await request.body())
        if content_type.startswith("multipart/form-data"):
            return await _read_upload(request)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_url=False)) from None
    raise HTTPException(415, "Send JSON, or upload a file as multipart/form-data")


async def _read_upload(request: Request) -> IngestRequest:
    if int(request.headers.get("content-length") or 0) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 1 MB")
    form = await request.form(max_files=1, max_fields=5)
    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise HTTPException(422, "Attach the file in a field named 'file'")

    filename = Path(upload.filename or "")
    if filename.suffix.lower() not in UPLOAD_EXTENSIONS:
        raise HTTPException(415, "Only .md and .txt files can be uploaded")
    raw = await upload.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "The file is larger than 1 MB")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(415, "The file must be UTF-8 text") from None

    title = form.get("title")
    return IngestRequest(
        session_id=form.get("session_id"),
        title=title if isinstance(title, str) and title.strip() else filename.stem,
        text=text,
    )


# -- App ----------------------------------------------------------------------------


def create_app(
    sessions: SessionManager | None = None, rate_limit: str | None = None
) -> FastAPI:
    """Build the app. Without `sessions`, the seed graph is built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if not hasattr(app.state, "sessions"):
            # Loads the embedding model, downloading it on the first run.
            app.state.sessions = SessionManager(await asyncio.to_thread(build_seed_engine))
        yield

    app = FastAPI(title="Jarvis Knowledge Agent", lifespan=lifespan)
    if sessions is not None:
        app.state.sessions = sessions

    limit = rate_limit or os.getenv("RATE_LIMIT") or DEFAULT_RATE_LIMIT
    limiter = Limiter(key_func=get_remote_address)
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limited)

    origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", API_KEY_HEADER],
    )
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def session_manager() -> SessionManager:
        return app.state.sessions

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            default_api_key_configured=bool(os.getenv("GEMINI_API_KEY", "").strip()),
        )

    @app.get("/api/graph")
    def graph(session_id: Annotated[str, Query(pattern=SESSION_ID_PATTERN)]) -> Graph:
        return Graph.model_validate(session_manager().get_engine(session_id).export_json())

    @app.post("/api/reset")
    def reset(body: SessionRequest) -> Graph:
        return Graph.model_validate(session_manager().reset(body.session_id).export_json())

    @app.post("/api/chat", response_class=StreamingResponse)
    @limiter.limit(limit, exempt_when=_uses_own_key)
    async def chat(
        request: Request,
        body: ChatRequest,
        x_custom_api_key: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """Stream the agent's events as Server-Sent Events, one JSON object each."""
        agent = _build_agent(session_manager().get_engine(body.session_id), x_custom_api_key)
        history = [turn.model_dump() for turn in body.history]

        async def stream() -> AsyncIterator[str]:
            async with aclosing(agent.run(body.message, history)) as events:
                async for event in events:
                    if await request.is_disconnected():
                        break
                    yield f"data: {json.dumps(event)}\n\n"

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/ingest")
    @limiter.limit(limit, exempt_when=_uses_own_key)
    async def ingest(
        request: Request,
        x_custom_api_key: Annotated[str | None, Header()] = None,
    ) -> IngestResponse:
        """Extract entities from JSON `{session_id, title, text}` or an uploaded file."""
        body = await _read_ingest_request(request)
        engine = session_manager().get_engine(body.session_id)
        agent = _build_agent(engine, x_custom_api_key)
        try:
            result, activity = await agent.ingest_text(body.title, body.text)
        except Exception as exc:
            logger.exception("Ingest failed")
            raise _gemini_http_error(exc) from None
        if not result.ok:
            raise HTTPException(422, result.summary)
        return IngestResponse(
            graph=Graph.model_validate(engine.export_json()),
            activated_node_ids=list(activity.activated),
            focus_node_ids=list(activity.focus),
            summary=result.summary,
        )

    return app


app = create_app()
