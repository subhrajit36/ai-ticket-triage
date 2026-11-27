"""
- Pipeline stage enum + StageTracker that enforces stage order in code.
- Run-level stages advance once per run; per-ticket stages get one tracker per ticket.
- An out-of-order transition raises PipelineStageError (a programming bug, never a model problem).
- Every transition is timestamped so run_manifest.json shows the order the stages actually ran in.
"""
from datetime import datetime, timezone
from enum import Enum


class Stage(str, Enum):
    INIT = "INIT"
    INPUTS_LOADED = "INPUTS_LOADED"
    TEXT_PREPROCESSED = "TEXT_PREPROCESSED"
    MODEL_PROMPTED = "MODEL_PROMPTED"
    STRUCTURED_OUTPUT_PARSED = "STRUCTURED_OUTPUT_PARSED"
    CONFIDENCE_CHECKED = "CONFIDENCE_CHECKED"
    ROUTED = "ROUTED"
    RESPONSE_GENERATED = "RESPONSE_GENERATED"
    RESULTS_SAVED = "RESULTS_SAVED"
    EVALUATION_COMPUTED = "EVALUATION_COMPUTED"
    VALIDATION_COMPLETED = "VALIDATION_COMPLETED"


RUN_STAGES = [
    Stage.INIT,
    Stage.INPUTS_LOADED,
    Stage.TEXT_PREPROCESSED,
    # per-ticket stages (TICKET_STAGES) run here, for every ticket
    Stage.RESULTS_SAVED,
    Stage.EVALUATION_COMPUTED,
    Stage.VALIDATION_COMPLETED,
]

TICKET_STAGES = [
    Stage.MODEL_PROMPTED,
    Stage.STRUCTURED_OUTPUT_PARSED,
    Stage.CONFIDENCE_CHECKED,
    Stage.ROUTED,
    Stage.RESPONSE_GENERATED,  # marked "skipped" for human_review tickets
]


class PipelineStageError(RuntimeError):
    pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class StageTracker:
    def __init__(self, order: list[Stage], name: str):
        self.order = list(order)
        self.name = name
        self.history: list[dict] = []
        self._idx = -1

    @property
    def current(self) -> Stage | None:
        return self.order[self._idx] if self._idx >= 0 else None

    @property
    def finished(self) -> bool:
        return self._idx == len(self.order) - 1

    def advance(self, stage: Stage, status: str = "done", detail: str | None = None) -> None:
        nxt = self.order[self._idx + 1] if self._idx + 1 < len(self.order) else None
        if stage != nxt:
            raise PipelineStageError(
                f"{self.name}: cannot enter {stage.value}; current={getattr(self.current, 'value', None)}, "
                f"expected next={getattr(nxt, 'value', None)}"
            )
        self._idx += 1
        entry = {"stage": stage.value, "status": status, "at": now_iso()}
        if detail:
            entry["detail"] = detail
        self.history.append(entry)

    def skip(self, stage: Stage, reason: str) -> None:
        self.advance(stage, status="skipped", detail=reason)
