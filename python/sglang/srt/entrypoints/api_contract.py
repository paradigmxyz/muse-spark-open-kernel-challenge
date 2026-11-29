"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

# A JSON parser yields exact `int`; `bool` is an int subclass the decoder rejects.
_EXACT_INT = frozenset((int,))


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_elide_accepted_token_ids(body))
    except JsonContractError as e:
        return str(e)
    return None


# The generated decoder checks token ids one Python call each (about 9 ms at 80K ids); ids it
# would accept become the accepted [] in the same key position, so only its own errors remain.
def _elide_accepted_token_ids(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    ids = body.get("input_ids")
    if not isinstance(ids, list) or not ids:
        return body
    if type(ids[0]) is list:
        accepted = all(
            type(row) is list and set(map(type, row)) <= _EXACT_INT for row in ids
        )
    else:
        accepted = set(map(type, ids)) <= _EXACT_INT
    return {**body, "input_ids": []} if accepted else body
