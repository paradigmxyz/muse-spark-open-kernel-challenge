"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


def _without_checked_token_ids(body: Any) -> Any:
    """`body` with a long `input_ids` list of plain ints swapped for a one-token stand-in."""
    ids = body.get("input_ids") if isinstance(body, dict) else None
    if not isinstance(ids, list) or len(ids) < 256:
        return body
    # The decoder's per-id rule: a plain int, not a bool or float.
    if set(map(type, ids)) != {int}:
        return body
    return {**body, "input_ids": ids[:1]}


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_without_checked_token_ids(body))
    except JsonContractError as e:
        return str(e)
    return None
