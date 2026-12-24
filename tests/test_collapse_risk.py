"""Unit tests for option-budget collapse_risk grading in laya_mcp.planning."""

from laya_mcp.capability import Capability
from laya_mcp.planning import plan_questions
from laya_mcp.protocol import Question


def _cap(checkpoint: str = "english", head_max_len: int = 192) -> Capability:
    return Capability(
        checkpoint=checkpoint,
        repo="convaiinnovations/laya",
        subfolder=None,
        encoder="answerdotai/ModernBERT-large",
        device="cpu",
        requested_device=None,
        degraded=False,
        max_len=1024,
        head_max_len=head_max_len,
        head_layers=2,
        temperature=(1.0, 1.0, 1.0),
        fitted_temperature_buckets=0,
        amp_dtype="fp16",
    )


def test_collapse_risk_none_for_small_choice() -> None:
    q = Question(
        id="team",
        type="choice",
        instructions="Route ticket",
        criteria={"billing": "invoices", "tech": "bugs"},
    )
    plan = plan_questions(_cap(), "Short state", {"team": q})
    assert plan.collapse_risk == "none"
    assert plan.questions[0].collapse_risk == "none"
    assert plan.to_dict()["collapse_risk"] == "none"


def test_collapse_risk_elevated_for_medium_choice() -> None:
    criteria = {f"opt_{i}": f"desc {i}" for i in range(8)}
    q = Question(id="cat", type="choice", instructions="Classify", criteria=criteria)
    plan = plan_questions(_cap(), "Short state", {"cat": q})
    assert plan.collapse_risk == "elevated"
    assert plan.questions[0].collapse_risk == "elevated"


def test_collapse_risk_high_for_wide_banking77_choice() -> None:
    criteria = {f"intent_{i}": f"banking intent {i}" for i in range(77)}
    q = Question(id="intent", type="choice", instructions="Classify intent", criteria=criteria)
    plan = plan_questions(_cap(), "Short state", {"intent": q})
    assert plan.collapse_risk == "high"
    assert plan.questions[0].collapse_risk == "high"
    assert any("high collapse risk" in w for w in plan.warnings)
