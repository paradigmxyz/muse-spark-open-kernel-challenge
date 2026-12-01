import torch

TABLE_A = (0, 128, 16, 32, 48, 64, 96, 192)
TABLE_B = (0, 16, 32, 48, 128, 64, 96, 192)
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
CODE_FIELDS = {
    (0, 0): ("A", 0, 4),
    (0, 1): ("A", 8, 12),
    (1, 0): ("B", 5, 11),
    (1, 1): ("B", 13, 19),
    (0, 2): ("A", 16, 20),
    (0, 3): ("A", 24, 28),
    (1, 2): ("B", 21, 27),
    (1, 3): ("B", 29, 3),
}
SCALE_SHIFT = 10


def table_registers(table) -> tuple[int, int]:
    lo = table[0] | table[1] << 8 | table[2] << 16 | table[3] << 24
    hi = table[4] | table[5] << 8 | table[6] << 16 | table[7] << 24
    return lo, hi


def _index_lut(table, device):
    return torch.tensor(
        [table.index(int(32 * m)) for m in E2M1_GRID], dtype=torch.int64, device=device
    )


def gate_up_rows(d_expert: int, device) -> torch.Tensor:
    tile = torch.arange(d_expert // 8, device=device)[:, None]
    g = torch.arange(8, device=device)[None, :]
    return torch.cat((8 * tile + g, d_expert + 8 * tile + g), dim=1)


def plain_rows(n: int, device) -> torch.Tensor:
    return torch.arange(n, device=device).view(n // 16, 16)
