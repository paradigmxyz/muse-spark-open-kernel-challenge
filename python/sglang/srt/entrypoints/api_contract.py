"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


_PLAIN_IDS_MIN_LEN = 1024


def _with_checked_input_ids(body: Any) -> Any:
    """Long all-int `input_ids` cut to one id: same verdicts and error texts."""
    if type(body) is dict:
        ids = body.get("input_ids")
        if (
            type(ids) is list
            and len(ids) >= _PLAIN_IDS_MIN_LEN
            and set(map(type, ids)) == {int}
        ):
            return {**body, "input_ids": ids[:1]}
    return body


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    try:
        GenerateRequest.from_json_value(_with_checked_input_ids(body))
    except JsonContractError as e:
        return str(e)
    return None
