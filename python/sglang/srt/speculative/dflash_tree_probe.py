TREE_PROBE_WARMUP = "dflash_tree_probe"


class DflashTreeProbe:
    """Retired startup acceptance probe: tree verification ships, so it retires at its first step.
    The warmup name still gates the startup profiles."""

    def __init__(self, *, max_rows: int):
        self.active = False

    def observe(self, **kwargs) -> None:
        return None
