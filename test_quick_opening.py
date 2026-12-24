"""The short opening and the faster hand-over (defaults: QUICK_OPENING on, model-written lead-in off).

"Hi <name>, I'm <interviewer>, and today I'll be conducting your interview for <role> at <company>. Can we begin?" - and on
"yes" the first question, with no CV speech, no doubts round and no spoken environment check.
"""
import pytest

import conductor
import refusals
from conductor import InterviewConductor
from test_conductor import (CAND_INTRO, INTRO, Harness, Q1, Q2, anyio_backend, harness_factory, strong)  # noqa: F401
from test_structured_opening import RES1, RES2

pytestmark = pytest.mark.anyio


def quick_harness(factory, **kw):
    h = factory(questions=(INTRO, CAND_INTRO, RES1, RES2, Q1, Q2), small_talk_rounds=2, **kw)
    h.conductor.company = "Acme Corp"
    h.conductor.spoken_role = "Backend Engineer"
    return h


# ------------------------------------------------------------------ wording
def test_the_introduction_is_one_short_breath_with_name_role_company_and_the_question():
    text = refusals.quick_introduction("en", "Priya", "Data Analyst", "Aarav", "Acme Corp")
    assert text == "Hi Priya, I'm Aarav, and today I'll be conducting your interview for the Data Analyst position at Acme Corp. Can we begin?"
    assert len(text.split()) <= 30


def test_company_and_role_are_optional_and_nothing_is_left_as_a_placeholder():
    text = refusals.quick_introduction("en", "", "", "Aarav", "")
    assert text == "Hi, I'm Aarav, and today I'll be conducting your interview. Can we begin?"


@pytest.mark.parametrize("language", ["en", "hi", "hinglish", "ta", "te", "bn", "mr", "gu", "kn", "ml", "pa"])
def test_every_language_has_the_short_introduction(language):
    text = refusals.quick_introduction(language, "Priya", "Analyst", "Aarav", "Acme")
    assert "{" not in text and "Aarav" in text and "Acme" in text


def test_acknowledgements_rotate_and_languages_without_them_say_nothing():
    assert {refusals.acknowledgement("en", n) for n in range(6)} == set(refusals.ACKNOWLEDGEMENTS["en"])
    assert refusals.acknowledgement("ta", 3) == ""


# ------------------------------------------------------------------ flow
async def test_opening_is_one_line_then_a_yes_starts_the_first_question(harness_factory):
    h = quick_harness(harness_factory)
    await h.conductor.start()
    assert len(h.spoken) == 1 and h.spoken[0].text.endswith("Can we begin?")
    assert "Acme Corp" in h.spoken[0].text and "CV" not in h.spoken[0].text
    first = await h.say("Yes, let's begin")
    assert first.action == "NEXT_QUESTION" and "Payments gateway".lower() in first.text.lower() or "resume mentions" in first.text.lower()
    assert len(h.spoken) == 2                       # introduction, then the question: nothing in between


async def test_there_is_no_spoken_environment_check_before_the_main_questions(harness_factory):
    h = quick_harness(harness_factory, evaluations=[strong(), strong()], composer_responses=[], depth_probe=False, max_followups=0)
    await h.conductor.start()
    await h.say("Yes")
    await h.say("I owned the whole payments service end to end and cut failures by half.")       # resume question 1
    await h.say("I profiled the API and removed the slow queries, latency dropped by 40 percent.")  # resume question 2
    said = " ".join(s.text for s in h.spoken)
    assert "quiet place" not in said and "hear me clearly" not in said
    assert h.runner.stage == "MAIN_INTERVIEW"


async def test_a_doubt_is_still_answered_before_beginning(harness_factory):
    h = quick_harness(harness_factory)
    await h.conductor.start()
    reply = await h.say("How long will this take?")
    assert "minutes" in reply.text and reply.action == "SMALL_TALK"
    assert h.runner.idx == 0                         # the interview did not start


async def test_not_yet_is_respected_and_silence_never_starts_the_interview(harness_factory):
    h = quick_harness(harness_factory)
    await h.conductor.start()
    await h.say("Wait, give me a minute")
    assert h.runner.stage != "MAIN_INTERVIEW" and h.runner.idx == 0
    assert not h.runner.readiness_confirmed


async def test_later_questions_start_with_a_short_fixed_acknowledgement_and_no_model_call(harness_factory):
    h = quick_harness(harness_factory, evaluations=[strong(), strong(), strong()], composer_responses=[], depth_probe=False, max_followups=0)
    await h.conductor.start()
    await h.say("Yes")
    await h.say("I owned the payments service and shipped it with a team of three over six months.")
    await h.say("I profiled the API and cut latency with caching and query tuning, measured by p95.")
    third = h.spoken[-1]
    assert any(third.text.startswith(a) for a in refusals.ACKNOWLEDGEMENTS["en"])
    assert h.provider.calls == [] or len(h.provider.calls) == 0       # the lead-in model call is off by default


# ------------------------------------------------------------------ settings
def test_quick_opening_and_no_leadin_are_the_defaults():
    import config
    assert config.QUICK_OPENING is True and config.LEADIN_LLM is False


def test_the_hand_over_is_prompt_and_barge_in_works_with_a_batch_recogniser():
    from agent import make_turn_handling
    batch = make_turn_handling(streaming_stt=False)
    streaming = make_turn_handling(streaming_stt=True)
    assert batch["interruption"]["min_words"] == 0 and batch["interruption"]["min_duration"] <= 0.7
    assert streaming["interruption"]["min_words"] == 1
    assert batch["endpointing"]["min_delay"] <= 1.0


def test_scribe_is_configured_with_server_side_commit_and_whisper_stays_the_default(monkeypatch):
    """Live finding: Scribe with its default manual commit finalised the candidate's first answer ~28 s late."""
    import agent
    monkeypatch.setattr(agent, "STT_PROVIDER", "elevenlabs")
    monkeypatch.setattr(agent, "ELEVENLABS_API_KEY", "k")
    engine, streaming = agent.build_stt("en")
    assert streaming is True and engine._opts.server_vad["vad_silence_threshold_secs"] <= 1.0
    monkeypatch.setattr(agent, "STT_PROVIDER", "groq")
    monkeypatch.setattr(agent, "GROQ_API_KEY", "k")
    assert agent.build_stt("en")[1] is False
    monkeypatch.setattr(agent, "STT_PROVIDER", "elevenlabs")
    monkeypatch.setattr(agent, "ELEVENLABS_API_KEY", "")
    assert agent.build_stt("en")[1] is False          # no key: quietly Whisper, never a broken recogniser


def test_scribe_is_always_pinned_never_auto_detects(monkeypatch):
    """Live findings: auto-detect wrote Russian for a short Hindi 'yes'; pinning English turned Hindi into invented English."""
    import agent
    monkeypatch.setattr(agent, "STT_PROVIDER", "elevenlabs")
    monkeypatch.setattr(agent, "ELEVENLABS_API_KEY", "k")
    monkeypatch.delenv("SCRIBE_ENGLISH_SESSION_LANGUAGE", raising=False)
    for session_language, code in (("en", "hi"), ("hi", "hi"), ("hinglish", "hi"), ("ta", "ta")):
        engine, _ = agent.build_stt(session_language)
        assert str(engine._opts.language_code) == code, session_language
    engine, _ = agent.build_stt("en")
    agent.retarget_scribe(engine, "ta")
    assert str(engine._opts.language_code) == "ta"


def test_noise_cancellation_never_blocks_a_session(monkeypatch):
    import sys, agent
    monkeypatch.setattr(agent, "NOISE_CANCELLATION", "off")
    assert agent.session_start_kwargs() == {}
    monkeypatch.setattr(agent, "NOISE_CANCELLATION", "bvc")
    assert agent.session_start_kwargs()["room_input_options"].noise_cancellation is not None
    monkeypatch.setattr(agent, "NOISE_CANCELLATION", "off")
    assert agent.session_start_kwargs() == {}
