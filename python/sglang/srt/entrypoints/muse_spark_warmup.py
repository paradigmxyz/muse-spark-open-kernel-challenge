import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import requests

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Arbitrary: prompts of different lengths in one batch, a few accepted blocks per request.
_PROMPT_LENS = (37, 101, 263, 509, 751)
_FOLLOWUP_LEN = 61
_LONG_PROMPT_TAIL = 101
_DECODE_STEPS = 16
_WAVES_PER_SIZE = 2
_ID_RANGE = (1000, 30000)
_FLUSH_TRIES, _FLUSH_RETRY_S = 60, 0.5


def battery_sizes(max_running_requests: Optional[int]) -> list[int]:
 cap = max_running_requests or 32
 sizes = [bs for bs in (2, 4, 8, 16, 32, 64) if bs < cap]
 return sizes + [cap] if cap > 1 else sizes


def run_warmup_battery(
 *,
 url: str,
 headers: dict,
 ssl_verify,
 timeout_s: float,
 max_running_requests: Optional[int],
 chunked_prefill_size: Optional[int],
 post=requests.post,
) -> bool:
 start = time.perf_counter()
 rng = random.Random(0)
 sizes = battery_sizes(max_running_requests)
 kwargs = dict(headers=headers, timeout=timeout_s, verify=ssl_verify)

 def random_ids(n: int) -> list[int]:
  return [rng.randrange(*_ID_RANGE) for _ in range(n)]

 def generate(input_ids: list[int]) -> bool:
  sampling_params = {
   "temperature": 0,
   "max_new_tokens": _DECODE_STEPS,
   "ignore_eos": True,
  }
  payload = {"input_ids": input_ids, "sampling_params": sampling_params}
  return post(url + "/generate", json=payload, **kwargs).status_code == 200

 def two_turns(pool, prompts: list[list[int]]) -> bool:
  followups = [ids + random_ids(_FOLLOWUP_LEN) for ids in prompts]
  return all(
   list(pool.map(generate, prompts)) + list(pool.map(generate, followups))
  )

 def flush() -> bool:
  for _ in range(_FLUSH_TRIES):
   if post(url + "/flush_cache", **kwargs).status_code == 200:
    return True
   time.sleep(_FLUSH_RETRY_S)
  return False

 try:
  ok = True
  with ThreadPoolExecutor(max(sizes, default=1)) as pool:
   for bs in sizes:
    for _ in range(_WAVES_PER_SIZE):
     prompts = [
      random_ids(_PROMPT_LENS[i % len(_PROMPT_LENS)])
      for i in range(bs)
     ]
     ok &= two_turns(pool, prompts)
   if chunked_prefill_size and chunked_prefill_size > 0:
    long_prompt = random_ids(chunked_prefill_size + _LONG_PROMPT_TAIL)
    ok &= two_turns(pool, [long_prompt])
  ok &= flush()
 except Exception as e:
  logger.warning(f"Warm-up battery failed ({type(e).__name__}: {e})")
  return False
 logger.info(
  f"Warm-up battery: batch sizes {sizes}, {time.perf_counter() - start:.1f} s, "
  f"all ok {ok}, DFLASH ride-along "
  f"{'on' if envs.SGLANG_ENABLE_DFLASH_RIDE_ALONG.get() else 'off'}"
 )
 return ok
