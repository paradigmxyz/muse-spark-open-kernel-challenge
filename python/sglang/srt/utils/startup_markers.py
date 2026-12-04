"""Replay per-rank startup markers."""

import logging
import sys


class StartupMarkers(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rows = {}
        from sglang.srt.utils.muse_stack import allowed
        self.active = allowed("mrk")
        if self.active:
            logging.getLogger().addHandler(self)

    def emit(self, record):
        try:
            text = record.getMessage()
            if text.startswith(("MUSE_", "kvr=", "dsh=")):
                self.rows[(record.name, text.split()[0].split("=")[0])] = text
        except Exception:
            pass

    def finish(self, group):
        try:
            self._finish(group)
        except Exception:
            pass

    def _finish(self, group):
        if not self.active:
            return
        logging.getLogger().removeHandler(self)
        model = sys.modules.get("sglang.srt.models.muse_spark")
        if model is not None:
            try:
                line = model._muse_kernel_status_line("verify-warm")
                self.rows = {k: v for k, v in self.rows.items() if not v.startswith(
                    ("MUSE_KERNELS[verify-start]", "MUSE_KERNELS[verify-warm]:", "MUSE_KERNELS[verify-warm]["))}
                self.rows["kernels"] = line
            except Exception:
                pass
            self.rows["install"] = "MUSE_PHASE[install] ltm=installed"
        if line := getattr(sys.modules.get("sglang.srt.model_executor.muse_calib"), "LINE", None):
            self.rows["calib"] = line
        from sglang.srt.utils.muse_stack import status_text

        if model is not None:
            self.rows["stack"] = "MUSE_STACK[tests] " + status_text()
            comm = sys.modules.get("sglang.srt.layers.muse_spark.muse_spark_prefill_comm")
            if comm is not None:
                try:
                    self.rows["comm"] = "MUSE_KERNELS[comm] " + comm.status_text()
                except Exception:
                    self.rows["comm"] = "MUSE_KERNELS[comm] comm=off(status)"
        workers = group.all_gather_object(sorted(set(self.rows.values())))
        if group.rank_in_group:
            return
        merged = {}
        for rank, rows in zip(group.ranks, workers):
            for text in rows:
                merged.setdefault(text, []).append(str(rank))
        for index, (text, ranks) in enumerate(merged.items()):
            ranks = ",".join(ranks)
            text = text.replace("\r", "\\r").replace("\n", "\\n")
            width = 1700
            count = -(-len(text) // width)
            for part in range(count):
                logging.warning("MUSE_READY[%d:%d/%d ranks=%s] %s", index, part + 1,
                                count, ranks, text[part * width:(part + 1) * width])
        if merged:
            logging.warning("MUSE_READY done ranks=%d records=%d", len(workers), len(merged))
