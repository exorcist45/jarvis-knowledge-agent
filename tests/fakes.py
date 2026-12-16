"""A scripted stand-in for the Gemini client, so tests run offline."""

from types import SimpleNamespace

from google.genai import errors, types


class FakeGemini:
    """Replays one scripted list of parts (or exception) per streamed call."""

    def __init__(self, *turns, extraction=None):
        self.turns = list(turns)
        self.extraction = extraction
        self.requests = []
        self.extraction_requests = []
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
        self.extraction_requests.append(contents)
        if isinstance(self.extraction, Exception):
            raise self.extraction
        return SimpleNamespace(parsed=self.extraction)


def text(value, thought=None):
    return types.Part(text=value, thought=thought)


def call(name, signature=None, **args):
    return types.Part(
        function_call=types.FunctionCall(name=name, args=args), thought_signature=signature
    )


def api_error(code, message):
    return errors.ClientError(code, {"error": {"code": code, "message": message}})
