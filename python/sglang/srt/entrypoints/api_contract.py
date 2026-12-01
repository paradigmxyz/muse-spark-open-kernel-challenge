"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_with_short_token_ids(body))
    except JsonContractError as e:
        return str(e)
    return None


def _with_short_token_ids(body: Any) -> Any:
    """The body with a flat `input_ids` of plain ints cut to its first element.

    The decoder checks token ids one at a time (about 7 ms for an 80K-token
    prompt, on the request's time to first token). Every element of a flat list
    of plain ints passes that check, so the decoder's verdict on the body is the
    same with the first element alone; any other `input_ids` is decoded as is.
    """
    ids = body.get("input_ids") if isinstance(body, dict) else None
    if isinstance(ids, list) and len(ids) > 1 and set(map(type, ids)) == {int}:
        return {**body, "input_ids": ids[:1]}
    return body
