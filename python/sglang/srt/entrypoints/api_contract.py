"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment (plain-int
token-id lists are pre-checked here by the same rule).
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

_TOKEN_ID_FIELDS = ("input_ids", "token_ids_logprob")


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_without_valid_token_ids(body))
    except JsonContractError as e:
        return str(e)
    return None


def _without_valid_token_ids(body: Any) -> Any:
    if not isinstance(body, dict):
        return body
    valid = {key: [] for key in _TOKEN_ID_FIELDS if _is_valid_token_ids(body.get(key))}
    return {**body, **valid}


def _is_valid_token_ids(value: Any) -> bool:
    # `type() is` rather than isinstance: the decoder rejects bool, a subclass of int.
    if type(value) is not list:
        return False
    element_types = set(map(type, value))
    if element_types <= {int}:
        return True
    return element_types == {list} and all(
        set(map(type, row)) <= {int} for row in value
    )
