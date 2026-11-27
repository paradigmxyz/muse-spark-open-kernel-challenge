# The S6 block layout and its packing follow prepare() of the muse_moe_w4a16 kernel of
# https://github.com/gauravjain14/muse-okc-submissions, Apache License 2.0
# (http://www.apache.org/licenses/LICENSE-2.0); modified.
from __future__ import annotations

import torch

HIDDEN = 4096
BLOCK_BYTES = 35840
_WORD_BYTES = 32768
W13_BYTES = 16 * (2 * HIDDEN // 256) * BLOCK_BYTES
W2_BYTES = 16 * (HIDDEN // 256) * BLOCK_BYTES
_CODE_BITS = (
 ((15, 8, 7, 6), (31, 24, 23, 22)),
 ((11, 4, 3, 2), (27, 20, 19, 18)),
 ((5, 30, 29, 28), (21, 14, 13, 12)),
 ((9, 26, 1, 0), (25, 10, 17, 16)),
)


def scales_fit(marlin_scale: torch.Tensor) -> bool:
 b = marlin_scale.reshape(-1).view(torch.uint8)
 return bool(((b == 0) | ((b >= 0xB8) & (b <= 0xF6))).all())


def global_scales(marlin_global_scale: torch.Tensor) -> torch.Tensor:
 return (marlin_global_scale.float() * 2.0**-119).contiguous()


def _gate_up_rows(device: torch.device) -> torch.Tensor:
 rg = torch.arange(HIDDEN // 8, device=device).view(-1, 1)
 r = torch.arange(16, device=device).view(1, 16)
 return torch.where(r < 8, 8 * rg + r, HIDDEN + 8 * rg + r - 8).flatten()


def _marlin_codes(qweight: torch.Tensor, rows: int) -> torch.Tensor:
 byts = qweight.contiguous().view(torch.uint8)
 nibbles = torch.stack((byts & 15, byts >> 4), -1).view(
  -1, rows // 64, 8, 4, 4, 2, 2, 2
 )
 return nibbles.permute(1, 4, 6, 2, 0, 7, 3, 5).reshape(rows, -1)


def _marlin_scales(scale: torch.Tensor, rows: int) -> torch.Tensor:
 o = torch.arange(64, device=scale.device)
 p = 8 * (o % 8) + o // 8
 p = (p & ~3) | torch.tensor([0, 2, 1, 3], device=scale.device)[p & 3]
 b = scale.contiguous().view(torch.uint8).view(-1, rows // 64, 64)[:, :, p]
 b = b.reshape(-1, rows).T
 return torch.where(b == 0, b, b - 0x78)


def _scale_words(f: torch.Tensor) -> torch.Tensor:
 words = [0, 0, 0]
 for rg in range(2):
  for rowhalf in range(2):
   for kk in range(3):
    words[kk] = words[kk] | f[:, rg, :, kk, rowhalf] << (
     4 + 6 * rg + 16 * rowhalf
    )
   last = f[:, rg, :, 3, rowhalf]
   words[rg] = words[rg] | (last & 15) << (16 * rowhalf)
   words[2] = words[2] | (last >> 4) << (2 * rg + 16 * rowhalf)
 return torch.stack(words, -1)


def _low_bytes(words: torch.Tensor) -> torch.Tensor:
 return words.contiguous().view(torch.uint8).view(-1, 8)[:, :4]


def _pack(codes: torch.Tensor, scales: torch.Tensor, out: torch.Tensor) -> None:
 num_rows = codes.shape[0]
 blocks = num_rows // 256
 codes = codes.masked_fill((scales == 0).repeat_interleave(16, dim=1), 0)
 c = codes.view(num_rows // 16, 2, 8, 16, 4, 4, 4, 2, 2)
 c = c.permute(3, 0, 4, 2, 5, 6, 7, 1, 8).reshape(-1, 8)
 word = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
 for slot in range(8):
  code = c[:, slot].long()
  for bit, position in zip((3, 2, 1, 0), _CODE_BITS[slot // 2][slot % 2]):
   word |= ((code >> bit) & 1) << position
 out[:, :, :_WORD_BYTES] = _low_bytes(word).reshape(16, blocks, _WORD_BYTES)
 f = scales.reshape(num_rows // 32, 2, 2, 8, 16, 4, 4).permute(4, 0, 1, 3, 6, 5, 2)
 f = f.reshape(-1, 2, 32, 4, 2).long()
 f = torch.where(f == 0, f, f - 0x40)
 out[:, :, _WORD_BYTES:] = _low_bytes(_scale_words(f)).reshape(16, blocks, -1)


def convert(
 *,
 w13: torch.Tensor,
 w13_scale: torch.Tensor,
 w2: torch.Tensor,
 w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
 num_experts, device = w13.shape[0], w13.device
 out13 = torch.empty((num_experts, W13_BYTES), dtype=torch.uint8, device=device)
 out2 = torch.empty((num_experts, W2_BYTES), dtype=torch.uint8, device=device)
 order = _gate_up_rows(device)
 for e in range(num_experts):
  _pack(
   _marlin_codes(w13[e], 2 * HIDDEN)[order],
   _marlin_scales(w13_scale[e], 2 * HIDDEN)[order],
   out13[e].view(16, -1, BLOCK_BYTES),
  )
  _pack(
   _marlin_codes(w2[e], HIDDEN),
   _marlin_scales(w2_scale[e], HIDDEN),
   out2[e].view(16, -1, BLOCK_BYTES),
  )
 return out13, out2
