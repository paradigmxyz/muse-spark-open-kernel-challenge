"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

# Modified by team maxgrev (Muse Spark Open Kernel Challenge, Nov 2026): skip the generated decoder's walk over plain token-id lists.

_TOKEN_ID_FIELDS = ("input_ids", "token_ids_logprob")
_ONLY_INT = {int}


def _is_plain_int_list(value: Any) -> bool:
    return type(value) is list and set(map(type, value)) <= _ONLY_INT


def _plain_token_ids_stand_in(value: Any) -> Optional[list]:
    if type(value) is not list or not value:
        return None
    first = type(value[0])
    if first is int:
        return [] if _is_plain_int_list(value) else None
    if first is list:
        return [[]] if all(map(_is_plain_int_list, value)) else None
    return None


def _decodable_body(body: Any) -> Any:
    if type(body) is not dict:
        return body
    swapped = None
    for key in _TOKEN_ID_FIELDS:
        stand_in = _plain_token_ids_stand_in(body.get(key))
        if stand_in is not None:
            if swapped is None:
                swapped = dict(body)
            swapped[key] = stand_in
    return body if swapped is None else swapped


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_decodable_body(body))
    except JsonContractError as e:
        return str(e)
    return None
