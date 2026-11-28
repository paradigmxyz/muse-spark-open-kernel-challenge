"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

_INT_ONLY = {int}


def _without_checked_input_ids(body: Any) -> Any:
    """`body` with a flat all-`int` `input_ids` list swapped for an empty one.

    The generated decoder checks token ids one at a time in Python, which for
    a long pre-tokenized prompt costs several times the JSON parse of the
    whole body. A list whose elements are all exactly `int` (`bool` is its own
    type) is one the decoder accepts, and so is `[]`, so its verdict on the
    substituted body is its verdict on `body`: only the element scan moves to
    C. Any other shape is left to the decoder and its error text.
    """
    if type(body) is dict:
        input_ids = body.get("input_ids")
        if type(input_ids) is list and set(map(type, input_ids)) == _INT_ONLY:
            return {**body, "input_ids": []}
    return body


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_without_checked_input_ids(body))
    except JsonContractError as e:
        return str(e)
    return None
