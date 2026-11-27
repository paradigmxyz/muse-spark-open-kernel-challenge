"""The HTTP JSON contract gate: `proto/sglang/api/v1` is the schema for both
the Rust and the Python server, so a `/generate` body the Python dataclass
parse admitted but the schema rejects is refused here with the schema's own
error text. The generated decoder is the single source of that judgment.
"""

from typing import Any, Optional

import msgspec

from sglang.api.v1.api_types import GenerateRequest, JsonContractError
from sglang.srt.environ import envs


def generate_contract_error(body: Any) -> Optional[str]:
    """The contract violation in a parsed `/generate` JSON body, or None."""
    if envs.SGLANG_ENABLE_HOST_PATH_CONTRACT.get() and type(body) is dict:
        ids = body.get("input_ids")
        if type(ids) is list:
            try:
                msgspec.convert(ids, type=list[int], strict=True)
            except (TypeError, ValueError):
                pass
            else:
                # The decoder validates fields independently and its output
                # is discarded, so skip revalidating the integer elements.
                body = dict(body, input_ids=[])
    try:
        GenerateRequest.from_json_value(body)
    except JsonContractError as e:
        return str(e)
    return None
