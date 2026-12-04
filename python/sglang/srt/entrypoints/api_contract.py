"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

# Below this length the generated decoder is cheap enough to run as is.
_FAST_TOKEN_IDS_MIN_LEN = 256


def _plain_int_list(value: Any) -> bool:
    """True for a flat list whose items are all exactly `int` (bool excluded, as
    the schema's i64 check excludes it): the schema accepts it as TokenIds."""
    return type(value) is list and set(map(type, value)) <= {int}


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    # A long flat `input_ids` list of plain ints is valid by itself; checking
    # it element by element in Python costs ~25 ms for 80k tokens. Check the
    # rest of the body with a one-token stand-in instead. Any other shape goes
    # through the full decoder, which also gives the error text.
    if type(body) is dict:
        ids = body.get("input_ids")
        if (
            type(ids) is list
            and len(ids) >= _FAST_TOKEN_IDS_MIN_LEN
            and _plain_int_list(ids)
        ):
            body = {**body, "input_ids": ids[:1]}
    try:
        GenerateRequest.from_json_value(body)
    except JsonContractError as e:
        return str(e)
    return None
