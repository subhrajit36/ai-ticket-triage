import pytest

from triage.replies import check_reply, fallback_reply, split_sentences
from triage.stages import RUN_STAGES, PipelineStageError, Stage, StageTracker


def test_stage_order_enforced():
    t = StageTracker(RUN_STAGES, "run")
    t.advance(Stage.INIT)
    with pytest.raises(PipelineStageError):
        t.advance(Stage.RESULTS_SAVED)  # skipping INPUTS_LOADED / TEXT_PREPROCESSED


def test_reply_checks(schema):
    ticket = "I withdrew funds two days ago and they are missing."
    assert check_reply("We're sorry your withdrawal has not arrived. Our team will look into it.", ticket, schema) == []
    assert any("sentences" in i for i in check_reply("Too short.", ticket, schema))
    assert any("numbers" in i for i in check_reply("Sorry about that. Your 500 USD is safe.", ticket, schema))
    assert any("timeline" in i for i in check_reply("Sorry. It will arrive within 24 hours.", ticket, schema))
    assert any("already taken" in i for i in check_reply("Sorry. We have refunded you.", ticket, schema))
    assert any("internal" in i for i in check_reply("Sorry. This is a login_access issue.", ticket, schema))


def test_fallback_reply_always_passes(schema):
    for urgency in schema["urgency_levels"]:
        reply = fallback_reply(urgency, schema["urgency_levels"])
        assert check_reply(reply, "", schema) == [] and 2 <= len(split_sentences(reply)) <= 4
