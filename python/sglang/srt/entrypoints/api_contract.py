"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError

_TOKEN_IDS_FIELDS = ("input_ids", "token_ids_logprob")


def _admitted_token_ids(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    types = set(map(type, value))
    if types <= {int}:
        return True
    return types == {list} and all(set(map(type, row)) <= {int} for row in value)


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    if isinstance(body, dict):
        admitted = [k for k in _TOKEN_IDS_FIELDS if _admitted_token_ids(body.get(k))]
        if admitted:
            body = {**body, **dict.fromkeys(admitted, [])}
    try:
        GenerateRequest.from_json_value(body)
    except JsonContractError as e:
        return str(e)
    return None
