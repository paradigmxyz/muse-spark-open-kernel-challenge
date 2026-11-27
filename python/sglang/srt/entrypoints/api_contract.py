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
        GenerateRequest.from_json_value(_elide_flat_int_input_ids(body))
    except JsonContractError as e:
        return str(e)
    return None


def _elide_flat_int_input_ids(body: Any) -> Any:
    # A flat list of exact ints always satisfies TokenIdsOrList, and so does [];
    # swapping it skips the decoder's per-id Python call (~60 ns per id).
    if not isinstance(body, dict):
        return body
    input_ids = body.get("input_ids")
    if type(input_ids) is not list or set(map(type, input_ids)) != {int}:
        return body
    return {**body, "input_ids": []}
