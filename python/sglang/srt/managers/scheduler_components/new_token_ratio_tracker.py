from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req

# A request whose whole decode fits under this bound is short enough that the
# sampled-decode heuristic below systematically under-estimates its true KV
# demand: short outputs run to max_new_tokens, so their remaining need is the
# full budget, not a 20-step guess. Reserving them exactly keeps admission from
# over-committing the KV pool and forcing retraction of guaranteed-needed work.
def _short_req_max() -> int:
    """Threshold for the short-request class (env-tunable at startup)."""
    return envs.SGLANG_MUSE_SHORT_REQ_MAX_NEW_TOKENS.get()


def is_short_request(req: "Req") -> bool:
    """Whether a request's decode is short enough to reserve exactly."""
    max_new = req.sampling_params.max_new_tokens
    return max_new is not None and 0 < max_new <= _short_req_max()


@dataclass(slots=True, kw_only=True)
class NewTokenRatioTracker:
    init: float
    min: float
    decay: float
    current: float

    @classmethod
    def from_config(cls) -> NewTokenRatioTracker:
        init = min(
            envs.SGLANG_INIT_NEW_TOKEN_RATIO.get()
            * get_schedule().schedule_conservativeness,
            1.0,
        )
        min_ratio = min(
            init * envs.SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR.get(),
            1.0,
        )
        decay = (init - min_ratio) / envs.SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS.get()
        return cls(init=init, min=min_ratio, decay=decay, current=init)

    def decay_step(self) -> None:
        self.current = max(self.current - self.decay, self.min)

    def reset(self) -> None:
        self.current = self.init

    @staticmethod
    def estimate_new_token_ratio_after_retract(reqs: Sequence[Req]) -> float:
        total_decoded_tokens = 0
        total_max_new_tokens = 0
        short_full_need = 0
        num_long = 0
        for r in reqs:
            max_new = r.sampling_params.max_new_tokens
            if max_new is None:
                max_new = 0
            total_max_new_tokens += max_new
            if 0 < max_new <= _short_req_max():
                # Short decodes run to completion: their whole budget is real
                # remaining demand, not a speculative fixed-step lookahead.
                short_full_need += max_new
            else:
                total_decoded_tokens += len(r.output_ids)
                num_long += 1
        new_estimate_ratio = (
            total_decoded_tokens
            + envs.SGLANG_RETRACT_DECODE_STEPS.get() * num_long
            + short_full_need
        ) / (total_max_new_tokens + 1)  # avoid zero division
        new_estimate_ratio = min(1.0, new_estimate_ratio)
        return new_estimate_ratio
