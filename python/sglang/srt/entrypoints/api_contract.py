"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


def _is_flat_int_list(value: Any) -> bool:
    return type(value) is list and len(value) > 1 and set(map(type, value)) == {int}


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    if type(body) is dict and _is_flat_int_list(body.get("input_ids")):
        body = {**body, "input_ids": body["input_ids"][:1]}
    try:
        GenerateRequest.from_json_value(body)
    except JsonContractError as e:
        return str(e)
    return None
