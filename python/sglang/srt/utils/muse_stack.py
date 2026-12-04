# SPDX-License-Identifier: Apache-2.0
"""Independent startup control/geometry self-tests for the optional Muse paths."""
import logging
import os
from types import SimpleNamespace

_STATE = {}
INSTALLED = {"comm", "dec", "mrk"}


def _test(name):
    import torch

    if name == "comm":
        from sglang.srt.layers.muse_spark.muse_spark_prefill_comm import ranges

        for n in (0, 1, 17, 8193, 16896):
            for k in (2, 4):
                spans = ranges(n, k)
                assert spans[0][0] == 0 and spans[-1][1] == n
                assert all(a <= b for a, b in spans)
                assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    elif name == "acc":
        from sglang.srt.speculative.dflash_acc import mask
        from sglang.kernels.ops.speculative.dflash import accept_tree

        m = mask("cpu")
        for row in range(16):
            depth = row if row < 8 else row - 7
            assert m[row].tolist() == [i == row or i < min(8, depth) for i in range(16)]
        for j in range(1, 9):
            for hit in (0, 1):
                c = torch.arange(16).reshape(1, 16)
                p = c + 1
                if j < 8:
                    p[0, j - 1] = 99
                c[0, j + 7] = p[0, j - 1] if hit else 100
                result, rows, hits = accept_tree(c, p, torch.tensor([31]))
                n = j + hit
                assert result[1].item() == n and result[4].item() == 31 + n
                assert hits.item() == hit and sorted(rows[0].tolist()) == list(range(16))
                assert rows[0, j].item() == (j + 7 if hit else j)
    elif name == "dec":
        from sglang.srt.speculative.dflash_step_graph import _vote

        assert _vote(SimpleNamespace(world_size=1), True)
        assert not _vote(SimpleNamespace(world_size=1), False)
    elif name == "ride":
        from sglang.srt.speculative.dflash_mixed import MAX_RIDE_TOKENS

        assert MAX_RIDE_TOKENS == 512
        assert [min(MAX_RIDE_TOKENS, 32 * w) + 16384 for w in (8, 16)] == [16640, 16896]
    elif name == "mrk":
        from sglang.srt.utils.startup_markers import StartupMarkers

        obj = SimpleNamespace(rows={})
        for text in ("MUSE_STACK[a] x=1", "MUSE_STACK[b] x=2", "ordinary"):
            StartupMarkers.emit(obj, logging.LogRecord("test", 30, "", 0, text, (), None))
        assert sorted(obj.rows.values()) == ["MUSE_STACK[a] x=1", "MUSE_STACK[b] x=2"]


def allowed(name):
    if name not in _STATE:
        reason = "omitted" if name not in INSTALLED else "disabled"
        if name in INSTALLED and os.getenv("SGLANG_MUSE_STACK_" + name.upper(), "1") != "0":
            try:
                _test(name)
                reason = "on"
            except Exception as exc:
                reason = "off(" + type(exc).__name__ + ")"
        _STATE[name] = reason
        logging.getLogger(__name__).warning("MUSE_STACK[%s] %s=%s", name, name, reason)
    return _STATE[name] == "on"


def status_text():
    return " ".join(name + "=" + _STATE.get(name, "pending" if name in INSTALLED else "omitted")
                    for name in ("comm", "dec", "acc", "ride", "mrk")) + " calib=omitted(byte-budget)"
