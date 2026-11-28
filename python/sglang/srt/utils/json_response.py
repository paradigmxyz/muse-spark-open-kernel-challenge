"""Utilities for JSON serialization in HTTP responses."""

from typing import Any

import orjson
from fastapi.responses import Response
from pydantic import BaseModel

# Keep response serialization behavior consistent across endpoints:
# - Support non-string dictionary keys used in some metadata payloads.
# - Support numpy scalars/arrays without pre-conversion.
ORJSON_RESPONSE_OPTIONS = orjson.OPT_NON_STR_KEYS | orjson.OPT_SERIALIZE_NUMPY


def dumps_json(content: Any) -> bytes:
    """Serialize content to JSON bytes using SGLang's ORJSON options."""
    return orjson.dumps(content, option=ORJSON_RESPONSE_OPTIONS)


class CumulativeStreamEncoder:
    """A meta_info list that every chunk of a cumulative stream repeats unchanged is encoded once: the same bytes."""

    _REPEATED_KEYS = ("input_token_logprobs", "input_top_logprobs", "input_token_ids_logprobs")

    def __init__(self):
        self._encoded = {}

    def dumps(self, out: Any) -> bytes:
        meta = out.get("meta_info") if isinstance(out, dict) else None
        if not isinstance(meta, dict) or not hasattr(orjson, "Fragment"):
            return dumps_json(out)
        reused = {}
        for key in self._REPEATED_KEYS:
            value = meta.get(key)
            if isinstance(value, list) and value:
                hit = self._encoded.get(key)
                if hit is None or hit[0] is not value or hit[1] != len(value):
                    hit = self._encoded[key] = (value, len(value), orjson.Fragment(dumps_json(value)))
                reused[key] = hit[2]
        if not reused:
            return dumps_json(out)
        return dumps_json({**out, "meta_info": {**meta, **reused}})


class SGLangORJSONResponse(Response):
    """ORJSON response with SGLang-specific serialization options."""

    media_type = "application/json"

    def render(self, content: Any) -> bytes:
        return dumps_json(content)


def orjson_response(content: Any, status_code: int = 200) -> Response:
    """Create a JSON response with stable ORJSON serialization options."""
    return SGLangORJSONResponse(content=content, status_code=status_code)


def model_json_response(content: Any) -> Any:
    """Serialize a pydantic result in one pass, skipping FastAPI's jsonable_encoder walk."""
    if not isinstance(content, BaseModel):
        return content
    return Response(
        content=content.model_dump_json(by_alias=True),
        media_type="application/json",
    )
