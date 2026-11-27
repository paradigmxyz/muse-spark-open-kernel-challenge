"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, List, Optional

import msgspec

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_truncate_valid_token_ids(body))
    except JsonContractError as e:
        return str(e)
    return None


def _truncate_valid_token_ids(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    token_ids = body.get("input_ids")
    if not isinstance(token_ids, list):
        return body
    try:
        # Strict `int` admits what the decoder's i64 does: ints, not bools or floats.
        msgspec.convert(token_ids, List[int], strict=True)
    except msgspec.ValidationError:
        return body
    # The decoder's verdict on a flat int list ignores its length, and its
    # per-element Python walk is most of the check on a long prompt.
    return {**body, "input_ids": token_ids[:1]}
