"""One qualification decision shared by packed layers on a TP worker."""

import logging
import weakref

_by_device = weakref.WeakValueDictionary()


class Gate:
    def __init__(self):
        self.backend = None
        self.failed = False
        self.status = {
            "humming_active": False,
            "humming_reason": "preparing",
            "humming_calls": 0,
            "humming_scratch_bytes": 0,
            "humming_selftest_maxdiff": None,
        }

    def prepare(self, layer, factory, vote):
        reason = ""
        try:
            if self.failed:
                reason = self.status["humming_reason"]
            else:
                if self.backend is None:
                    self.backend = factory(self.status)
                self.backend.prepare_local(layer)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"[:300]
        maximum = self.status["humming_selftest_maxdiff"]
        try:
            votes = vote((reason, maximum))
            reason = next((why for why, _ in votes if why), "")
            maximum = max((m for _, m in votes if m is not None), default=None)
        except Exception as exc:
            reason = f"TP preparation vote: {exc}"[:300]
        if reason:
            if not self.failed:
                logging.getLogger(__name__).warning(
                    "Muse Humming prefill disabled: %s", reason
                )
            self.failed = True
            self.backend = None
        self.status.update(
            humming_active=not reason,
            humming_reason=reason or "passed",
            humming_selftest_maxdiff=maximum,
        )

    def report(self):
        state = self.status.copy()
        if self.backend is not None:
            state["humming_calls"] = self.backend.calls.item()  # explicit /server_info
        return state


def attach(layer):
    key = layer.w13_weight.device
    gate = _by_device.get(key)
    if gate is None:
        gate = Gate()
        _by_device[key] = gate
    layer._muse_humming_gate = gate
    return gate


def abort_worker(reason):
    # A bootstrap failure can precede attachment to the current layer.
    for gate in tuple(_by_device.values()):
        gate.failed = True
        gate.backend = None
        gate.status.update(humming_active=False, humming_reason=reason)
