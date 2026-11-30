# SPDX-License-Identifier: Apache-2.0
import threading
import torch
_states = {}
_lock = threading.RLock()
def state(w):
 from sglang.srt.layers.okc_router import State
 key = (w.device.index,w.data_ptr())
 version = None if torch.is_inference(w) else w._version
 with _lock:
  entry = _states.get(key)
  if entry is None or entry.version != version:
   if torch.cuda.is_current_stream_capturing():
    raise RuntimeError('Warm OKCK before graph capture')
   entry = _states[key] = State(w)
 return entry
def eligible(x,w):
 return (x.is_cuda and x.device == w.device and x.device.index == torch.cuda.current_device()
  and x.dtype == torch.bfloat16 and w.dtype == torch.float32 and x.ndim == 2 and tuple(w.shape) == (256,8192)
  and 9 <= x.shape[0] <= 256 and x.shape[1] == 8192 and x.is_contiguous() and w.is_contiguous()
  and x.data_ptr()%16 == w.data_ptr()%16 == 0 and torch.cuda.get_device_capability(x.device) == (9,0))
def try_router(x,w):
 if not eligible(x,w): return None
 return state(w).run(x)
