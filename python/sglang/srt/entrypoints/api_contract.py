"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

from sglang.api.v1.api_types import GenerateRequest, JsonContractError


_TOKEN_IDS_KEY = b'"input_ids"'


def _ids_literal_has_no_bool(raw: bytes) -> bool:
    """Whether the body's top-level `input_ids` array, known to hold only
    integers and booleans, holds no boolean, read off the bytes.

    Without a backslash the key is spelled literally. The first bracket pair
    after its first occurrence is the key's array unless the key comes (again)
    inside or behind the pair: no quote inside and no key behind rule that out.
    Of `true`, `false` and an integer only the integer has no "e".
    """
    start = raw.find(b"[", raw.find(_TOKEN_IDS_KEY))
    end = raw.find(b"]", start)
    return (
        0 <= start < end
        and b"\\" not in raw
        and raw.find(b'"', start, end) < 0
        and raw.find(_TOKEN_IDS_KEY, end) < 0
        and raw.find(b"e", start, end) < 0
    )


def _token_ids_checked(body: Any, validated_raw: Optional[bytes]) -> Any:
    """`body` with a flat `input_ids` array of integers replaced by an empty one.

    Ids the request model has validated are integers and booleans, and
    `validated_raw` shows whether a boolean is among them; otherwise one pass.
    """
    if isinstance(body, dict):
        ids = body.get("input_ids")
        if isinstance(ids, list) and (
            (
                validated_raw is not None
                and len(ids) > 0
                and isinstance(ids[0], int)
                and _ids_literal_has_no_bool(validated_raw)
            )
            or set(map(type, ids)) == {int}
        ):
            return {**body, "input_ids": []}
    return body


def generate_contract_error(
    body: Any, validated_raw: Optional[bytes] = None
) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None.
    `validated_raw`: the body's bytes, if the request model accepted its ids."""
    try:
        GenerateRequest.from_json_value(_token_ids_checked(body, validated_raw))
    except JsonContractError as e:
        return str(e)
    return None
