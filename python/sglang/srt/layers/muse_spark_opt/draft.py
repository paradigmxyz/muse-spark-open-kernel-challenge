import logging
from sglang.srt.layers.muse_spark_opt import draft_fc, draft_hidden_proj, draft_weight_layout, verify_argmax
logger = logging.getLogger(__name__)
def load_draft_components(*, draft_model) -> None:
    draft_fc.load(fc=draft_model.fc)
    changed = draft_weight_layout.load(draft_model=draft_model)
    draft_hidden_proj.load()
    verify_argmax.load()
    logger.info(
        "muse_spark_opt draft: fc split %s, %d conv projections column-major, hidden projection %s, verify argmax %s",
        "on" if draft_fc.COMPONENT.active else "off",
        changed,
        "on" if draft_hidden_proj.COMPONENT.active else "off",
        "on" if verify_argmax.COMPONENT.active else "off",
    )
