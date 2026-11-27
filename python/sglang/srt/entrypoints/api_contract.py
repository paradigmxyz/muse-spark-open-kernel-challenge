"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    ids = body.get("input_ids") if isinstance(body, dict) else None
    if type(ids) is list and set(map(type, ids)) <= {int}:
        # Exact ints are what the decoder's per-element Python loop admits
        # (~7 ms for an 80K-token prompt); this C-level scan gives the same
        # verdict, so the rest of the body is checked with a stand-in.
        body = {**body, "input_ids": []}
    try:
        GenerateRequest.from_json_value(body)
    except JsonContractError as e:
        return str(e)
    return None
