import asyncio
from languages import LANGUAGE_CONFIGS
import datetime
import hmac
import json
import logging
import os
import subprocess
import sys
import uuid

from fastapi import FastAPI, Depends, HTTPException, UploadFile, File, Form, Header, BackgroundTasks
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from sqlalchemy import func
from sqlalchemy.orm import Session
from livekit import api as lk_api

from config import AGENT_NAME, LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET, AGENT_SERVICE_KEY

logger = logging.getLogger("workmate-api")

# Must match agent.py's WorkerOptions(agent_name=...) — LiveKit Cloud requires explicit
# dispatch (rather than implicit any-worker dispatch) for projects with the Agents feature
# enabled, otherwise the worker never receives a job for the room.
import states
from db import (
    init_db, get_db, SessionLocal, Role, Candidate, Interview, InterviewTurn, Report, CoverageResult,
    IntegrityEvent, transition_interview, ConcurrentTransitionError,
    REPORT_PENDING, REPORT_PROCESSING, REPORT_READY, REPORT_FAILED,
)
from resume_parser import extract_text_from_pdf, parse_resume
import interview_flow as flow
from topic_guard import is_duplicate_question
import voice_settings
from focus import build_focus_areas
from intelligence_report import build_intelligence
import planner as planner_module
from planner import build_interview_plan, generate_dynamic_questions, warm_question_bank_embeddings
from scoring import (score_answer_content, score_communication, aggregate_final_score, generate_overall_summary,
                     guard_recommendation, evaluation_status)
from evaluation import collect_question_results, ended_early
from roles import competencies_for_role, detect_role_type
from interaction_guard import NON_ANSWER_INTENTS
from voice_config import VALID_V3_SPEAKERS, clamp_pace, resolve_voice

init_db()
app = FastAPI(title="Workmate.IQ Interview Agent (MVP)")
app.mount("/static", StaticFiles(directory="static"), name="static")


def _is_production() -> bool:
    """APP_ENV=production, or a PaaS that announces itself (Render sets RENDER=true)."""
    return (os.getenv("APP_ENV", "").lower() == "production") or bool(os.getenv("RENDER"))


if _is_production() and not AGENT_SERVICE_KEY:
    # Without the key every privileged endpoint (agent context, report, transcript, token minting) is open to anyone
    # who knows an interview id. Refuse to start rather than run that way.
    raise RuntimeError("AGENT_SERVICE_KEY must be set when running in production (APP_ENV=production / RENDER).")
if not AGENT_SERVICE_KEY:
    logger.warning("AGENT_SERVICE_KEY is not set: privileged endpoints are OPEN. Acceptable on localhost only.")


# Plan fields that exist for the interviewer and the evaluator. They must never reach a candidate's browser: the
# expected topics are the answer key, and the focus/competency tags reveal how the answer will be scored.
_CANDIDATE_VISIBLE_QUESTION_FIELDS = ("id", "type", "question_text", "topic", "time_limit")


def public_plan(plan: dict | None) -> dict:
    """The plan as a candidate-safe / listing-safe value: ids, kinds, wording, time limit. No rubric data."""
    return {"questions": [{k: q[k] for k in _CANDIDATE_VISIBLE_QUESTION_FIELDS if k in q}
                          for q in (plan or {}).get("questions", [])]}


def require_service_key(x_agent_key: str | None = Header(default=None)):
    """Service-to-service auth for the agent API (plan §10 — 'no authentication on the agent
    API' was flagged as a pre-public-exposure blocker).

    Enabled only when AGENT_SERVICE_KEY is configured — this keeps local/dev setups that
    haven't set it working unchanged, but any deployment that sets the env var gets every
    mutating/internal endpoint locked down. Set AGENT_SERVICE_KEY before exposing this service
    beyond localhost.
    """
    if not AGENT_SERVICE_KEY:
        return
    if not x_agent_key or not hmac.compare_digest(x_agent_key, AGENT_SERVICE_KEY):
        raise HTTPException(401, "missing or invalid X-Agent-Key")

_agent_process: subprocess.Popen | None = None


@app.on_event("startup")
def _start_agent_worker():
    """Run the LiveKit voice agent as a background subprocess of this same web process.

    Render's (and most PaaS) free tier only runs "web" service types (ones that bind to a
    port) — a separate background worker requires a paid plan. Since a free web service's
    container can run whatever additional processes it wants internally, spawning the agent
    worker here means the whole app (API + voice agent) fits inside one free web service.
    Guarded by RUN_AGENT_INLINE so local dev can keep running `python agent.py dev` separately
    (the default local flow) without spawning a duplicate worker.
    """
    global _agent_process
    if os.getenv("RUN_AGENT_INLINE", "false").lower() != "true":
        return
    logger.info("Starting LiveKit agent worker as a subprocess (RUN_AGENT_INLINE=true)")
    _agent_process = subprocess.Popen([sys.executable, "agent.py", "start"])


@app.on_event("startup")
def _warm_embeddings():
    """Embed the question bank in the background so the first interview created after a restart
    doesn't wait on the embedding provider (it took 15-24s cold, past the web app's request timeout)."""
    import threading
    threading.Thread(target=warm_question_bank_embeddings, name="warm-embeddings", daemon=True).start()


@app.on_event("shutdown")
def _stop_agent_worker():
    if _agent_process is not None and _agent_process.poll() is None:
        _agent_process.terminate()


@app.get("/")
def index():
    return FileResponse("static/hr.html")


@app.post("/v1/roles", dependencies=[Depends(require_service_key)])
def create_role(name: str = Form(...), db: Session = Depends(get_db)):
    # Competencies (and, via planner.py, which question-bank questions are eligible) are
    # derived from the role name — "Frontend Developer" and "Product Manager" get different
    # interviews, not the same generic backend-flavored one.
    role = Role(name=name, competencies=competencies_for_role(name))
    db.add(role)
    db.commit()
    return {"id": role.id, "name": role.name, "competencies": role.competencies}


@app.post("/v1/candidates", dependencies=[Depends(require_service_key)])
def create_candidate(name: str = Form(...), email: str = Form(""), db: Session = Depends(get_db)):
    cand = Candidate(name=name, email=email)
    db.add(cand)
    db.commit()
    return {"id": cand.id, "name": cand.name}


@app.post("/v1/candidates/{candidate_id}/resume", dependencies=[Depends(require_service_key)])
async def upload_resume(candidate_id: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    cand = db.get(Candidate, candidate_id)
    if not cand:
        raise HTTPException(404, "candidate not found")
    raw = await file.read()
    text = extract_text_from_pdf(raw) if file.filename.lower().endswith(".pdf") else raw.decode("utf-8", "ignore")
    cand.resume_text = text
    cand.evidence_profile = parse_resume(text)
    db.commit()
    return {"id": cand.id, "evidence_profile": cand.evidence_profile}


MAX_HR_QUESTIONS = 20


MAX_FOCUS_INPUT = 30


def _parse_focus_areas(raw: str, role_competencies: list[dict]):
    """HR's weighted skills / priorities for the round: JSON list of {name, weight?, priority?, note?}.
    Malformed input is rejected (HR intent must not be silently dropped); junk items inside are ignored."""
    if not raw or not raw.strip():
        return build_focus_areas(None, role_competencies)
    try:
        items = json.loads(raw)
    except ValueError:
        raise HTTPException(422, "focus_areas must be valid JSON")
    if not isinstance(items, list) or len(items) > MAX_FOCUS_INPUT:
        raise HTTPException(422, f"focus_areas must be a list of at most {MAX_FOCUS_INPUT} items")
    return build_focus_areas(items, role_competencies)


MAX_HR_FOLLOWUPS = 3


def _parse_hr_questions(raw: str, role_competencies: list[dict]) -> list[dict]:
    """HR-configured questions arrive as a JSON list of {id?, text, topic?, time_limit?}. They are
    validated and normalised into plan questions here; a malformed payload is rejected outright
    rather than silently dropped, since HR-defined questions must be respected."""
    if not raw or not raw.strip():
        return []
    try:
        items = json.loads(raw)
    except ValueError:
        raise HTTPException(422, "hr_questions must be a JSON list")
    if not isinstance(items, list) or len(items) > MAX_HR_QUESTIONS:
        raise HTTPException(422, f"hr_questions must be a list of at most {MAX_HR_QUESTIONS} questions")
    top = [c["key"] for c in sorted(role_competencies or [], key=lambda c: -c.get("weight", 0))[:2]] \
        or ["practical_application", "problem_solving"]
    questions = []
    for i, item in enumerate(items, 1):
        text = str((item or {}).get("text") or "").strip() if isinstance(item, dict) else ""
        if not text or len(text) > 1500:
            raise HTTPException(422, f"hr_questions[{i - 1}] needs non-empty text of at most 1500 characters")
        try:
            time_limit = int(item.get("time_limit") or item.get("timeLimit") or 0)
        except (TypeError, ValueError):
            time_limit = 0
        # HR decides how many follow-ups THIS question may get (0 = none). Absent means one.
        raw_followups = item.get("followUps", item.get("followups", item.get("max_followups")))
        try:
            followups = max(0, min(MAX_HR_FOLLOWUPS, int(raw_followups))) if raw_followups not in (None, "") else 1
        except (TypeError, ValueError):
            followups = 1
        questions.append({
            "id": f"hr_{i}", "type": "hr", "difficulty": "medium", "competencies": top, "max_followups": followups,
            "question_text": text, "topic": str(item.get("topic") or "").strip()[:80],
            "expected_topics": [], "followup_topics": [],
            **({"time_limit": max(30, min(600, time_limit))} if time_limit else {}),
        })
    return questions


def _validated_voice(gender: str, speaker: str, pace: float | None) -> dict:
    gender = (gender or "").strip().lower()
    speaker = (speaker or "").strip().lower()
    if gender and gender not in ("male", "female"):
        raise HTTPException(422, "voice_gender must be 'male' or 'female'")
    if speaker and speaker not in VALID_V3_SPEAKERS:
        raise HTTPException(422, f"voice_speaker must be one of {sorted(VALID_V3_SPEAKERS)}")
    return {"voice_gender": gender or None, "voice_speaker": speaker or None,
            "voice_pace": clamp_pace(pace) if pace is not None else None}


class VoiceProviderUpdate(BaseModel):
    provider: str
    expectedVersion: int | None = None


@app.get("/v1/settings/voice-provider", dependencies=[Depends(require_service_key)])
def get_voice_provider(db: Session = Depends(get_db)):
    return voice_settings.describe(db)


@app.put("/v1/settings/voice-provider", dependencies=[Depends(require_service_key)])
def put_voice_provider(body: VoiceProviderUpdate, x_actor: str = Header(""), db: Session = Depends(get_db)):
    """Called by the platform backend after it has authenticated an admin and checked their permission.
    `X-Actor` names that admin for the audit trail; browsers never reach this endpoint directly."""
    try:
        result = voice_settings.set_provider(db, body.provider, x_actor, body.expectedVersion)
    except voice_settings.VoiceSettingsError as exc:
        raise HTTPException(exc.status, exc.message)
    logger.info("voice provider changed to %s by %s", result["provider"], x_actor[:120])
    return {**result, "message": "Voice provider updated successfully"}


PERSONALIZED_QUESTIONS = (os.getenv("PERSONALIZED_QUESTIONS") or "true").strip().lower() not in ("0", "false", "no", "off")
HISTORY_INTERVIEWS = int(os.getenv("QUESTION_HISTORY_INTERVIEWS") or 3)
_NOT_REPEATABLE_TYPES = {"introduction", "candidate_introduction", "hr"}       # HR's own wording is asked every time, on purpose


def _recent_question_history(db: Session, cand: Candidate, role_id: str) -> tuple[list[str], set[str]]:
    """Questions this person was recently asked for this same role (same candidate record, or the same email on this role),
    so a re-attempt does not simply replay them. Used only to AVOID repeats; nothing from it is ever shown to anyone."""
    ids = {cand.id}
    if cand.email:
        ids |= {row[0] for row in db.query(Candidate.id).filter(func.lower(Candidate.email) == cand.email.lower()).all()}
    plans = [row[0] for row in db.query(Interview.plan).filter(Interview.role_id == role_id, Interview.candidate_id.in_(ids))
             .order_by(Interview.created_at.desc()).limit(HISTORY_INTERVIEWS).all()]
    texts, qids = [], set()
    for plan in plans:
        for q in (plan or {}).get("questions", []):
            if q.get("type") in _NOT_REPEATABLE_TYPES or not q.get("question_text"):
                continue
            texts.append(q["question_text"])
            qids.add(q["id"])
    return texts, qids


def _dynamic_questions_for(db: Session, role: Role, cand: Candidate, experience_level: str, avoid_texts: list[str]) -> list[dict]:
    """The role-specific scenario questions for ONE interview.

    Normally a fresh set written for this candidate's evidence, level and role, different from what they were recently
    asked (same competencies and difficulty as everyone else, so results stay comparable). If generation fails, the
    interview still gets a role-level set - cached per ROLE, never per candidate - and the failure is logged. A
    candidate-specific set is stored only inside that candidate's own interview plan, so it cannot reach anyone else."""
    if PERSONALIZED_QUESTIONS:
        try:
            return planner_module.generate_personalized_questions(
                role.name, role.competencies, cand.evidence_profile or {}, 2,
                experience_level=experience_level, avoid_texts=avoid_texts)
        except Exception:  # noqa: BLE001 - logged; the role-level set below is the controlled fallback
            logger.warning("personalised question generation failed for interview of role=%s: using the role-level set",
                           role.id, exc_info=True)
    if role.generated_questions is None:
        try:
            role.generated_questions = generate_dynamic_questions(role.name, role.competencies, count=2)
        except Exception:
            role.generated_questions = []
        db.commit()
    fresh = [q for q in role.generated_questions if not is_duplicate_question(q.get("question_text", ""), avoid_texts, 0.6)]
    return fresh or role.generated_questions


@app.post("/v1/interviews", dependencies=[Depends(require_service_key)])
def create_interview(candidate_id: str = Form(...), role_id: str = Form(...),
                      duration_minutes: int = Form(30),
                      hr_questions: str = Form(""), questions_json: str = Form(""),
                      focus_areas: str = Form(""),
                      allowed_languages: str = Form(""), allow_language_switch: bool = Form(True),
                      only_hr_questions: bool = Form(False), display_role: str = Form(""), company_name: str = Form(""),
                      experience_level: str = Form(""),
                      max_followups_per_question: int | None = Form(None),
                      coverage_threshold: float | None = Form(None),
                      depth_probe_enabled: bool = Form(True),
                      voice_gender: str = Form(""), voice_speaker: str = Form(""),
                      voice_pace: float | None = Form(None),
                      db: Session = Depends(get_db)):
    cand = db.get(Candidate, candidate_id)
    role = db.get(Role, role_id)
    if not cand or not role:
        raise HTTPException(404, "candidate or role not found")

    hr_question_list = _parse_hr_questions(hr_questions or questions_json, role.competencies)
    focus_list = _parse_focus_areas(focus_areas, role.competencies)
    if max_followups_per_question is not None and not 0 <= max_followups_per_question <= 5:
        raise HTTPException(422, "max_followups_per_question must be between 0 and 5")
    if coverage_threshold is not None and not 0.3 <= coverage_threshold <= 0.95:
        raise HTTPException(422, "coverage_threshold must be between 0.3 and 0.95")
    voice_fields = _validated_voice(voice_gender, voice_speaker, voice_pace)
    allowed = [c for c in dict.fromkeys(x.strip() for x in allowed_languages.split(",")) if c]
    bad = [c for c in allowed if c not in SUPPORTED_LANGUAGES]
    if bad:
        raise HTTPException(422, f"allowed_languages has unknown languages: {bad}")
    try:
        voice_provider = voice_settings.resolve_for_new_interview(db)    # fixed for this interview from now on
    except voice_settings.VoiceSettingsError as exc:
        raise HTTPException(exc.status, exc.message)

    avoid_texts, avoid_ids = _recent_question_history(db, cand, role_id)
    dynamic_questions = _dynamic_questions_for(db, role, cand, experience_level.strip()[:80], avoid_texts)

    plan = build_interview_plan(
        role_competencies=role.competencies,
        role_name=role.name,
        evidence_profile=cand.evidence_profile or {},
        min_questions=4,
        max_questions=7,
        cached_dynamic_questions=dynamic_questions,
        hr_questions=hr_question_list,
        focus_areas=focus_list,
        avoid_ids=avoid_ids,
        avoid_texts=avoid_texts,
        only_hr=bool(only_hr_questions and hr_question_list),
    )

    extra = {}
    if max_followups_per_question is not None:
        extra["max_followups_per_question"] = max_followups_per_question
    if coverage_threshold is not None:
        extra["coverage_threshold"] = coverage_threshold
    interview = Interview(
        candidate_id=candidate_id,
        role_id=role_id,
        duration_minutes=duration_minutes,
        plan=plan,
        voice_provider=voice_provider,
        status=states.CREATED,
        experience_level=(experience_level.strip()[:80] or None),
        depth_probe_enabled=int(depth_probe_enabled),
        allowed_languages=allowed or None, allow_language_switch=int(allow_language_switch),
        only_hr_questions=int(bool(only_hr_questions and hr_question_list)),
        display_role=(display_role.strip()[:80] or None),
        company_name=(company_name.strip()[:80] or None),
        **voice_fields,
        **extra,
    )
    db.add(interview)
    db.commit()
    interview.room_name = f"interview-{interview.id}"
    db.commit()
    transition_interview(db, interview, states.PLANNED, reason="plan generated")
    # The caller gets the questions' wording, not their rubrics. The full plan stays server-side and is read by the
    # voice agent through /agent-context (service key).
    return {"id": interview.id, "room_name": interview.room_name, "plan": public_plan(plan)}


def _status_label(status: str) -> str:
    return "completed" if states.is_terminal(status) or status in (states.FINALIZING, states.COMPLETED) else status.lower()


def _service_authorised(x_agent_key: str | None) -> bool:
    """True only when a service key is configured AND the caller presented it."""
    return bool(AGENT_SERVICE_KEY and x_agent_key and hmac.compare_digest(x_agent_key, AGENT_SERVICE_KEY))


@app.get("/v1/interviews/{interview_id}")
def get_interview(interview_id: str, x_agent_key: str | None = Header(default=None), db: Session = Depends(get_db)):
    """Same URL, two views, chosen by credentials:

      * a caller presenting the service key (the HR/candidate-portal backend, the voice agent) gets the full internal
        view, exactly as before - the backend resumes interviews from `plan` and `status`;
      * anyone else (a candidate's browser) gets only that the interview exists, what it is for and where it stands.
        No plan, rubric, scoring configuration or voice/provider internals.
    """
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if _service_authorised(x_agent_key):
        return _agent_view(interview)
    return {
        "id": interview.id, "status": _status_label(interview.status),
        "role": interview.role.name, "language": interview.language,
        "duration_minutes": interview.duration_minutes,
        "question_count": sum(1 for q in public_plan(interview.plan)["questions"] if q.get("question_text")),
    }


@app.get("/v1/interviews/{interview_id}/agent-context", dependencies=[Depends(require_service_key)])
def get_agent_context(interview_id: str, db: Session = Depends(get_db)):
    """The voice agent's full view of the interview, including the question plan. Service-to-service only."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    return _agent_view(interview)


def _agent_view(interview) -> dict:
    candidate = interview.candidate
    return {
        "id": interview.id, "status": interview.status, "room_name": interview.room_name,
        "plan": interview.plan, "candidate": interview.candidate.name, "role": interview.role.name,
        "role_display": interview.display_role or interview.role.name,
        "company_name": interview.company_name or "",
        "language": interview.language,
        "allowed_languages": interview.allowed_languages or [],
        "allow_language_switch": bool(interview.allow_language_switch if interview.allow_language_switch is not None else 1),
        # Exposed so the agent can wire the HR-configured threshold instead of a hardcoded
        # default (Workmate_production_scalable_fix_plan_v2.md #5), and so it can fence
        # in-flight LLM/TTS results against the authoritative server-side state (#2).
        "coverage_threshold": interview.coverage_threshold,
        "max_followups_per_question": interview.max_followups_per_question,
        "generation_id": interview.generation_id,
        "duration_minutes": interview.duration_minutes,
        "experience_level": interview.experience_level,
        "depth_probe_enabled": bool(interview.depth_probe_enabled if interview.depth_probe_enabled is not None else 1),
        "voice": {"gender": interview.voice_gender, "speaker": interview.voice_speaker, "pace": interview.voice_pace},
        "voice_provider": interview.voice_provider,
        "progress": interview.progress,
        # What the interviewer may say it noticed in this candidate's CV - only items verified against the resume text,
        # never the resume itself. Scoped to this interview's own candidate row.
        "candidate_profile": flow.profile_facts(candidate.evidence_profile, candidate.resume_text),
    }


SUPPORTED_LANGUAGES = set(LANGUAGE_CONFIGS)


@app.post("/v1/interviews/{interview_id}/voice", dependencies=[Depends(require_service_key)])
def set_interview_voice(interview_id: str, voice_gender: str = Form(""), voice_speaker: str = Form(""),
                         voice_pace: float | None = Form(None), db: Session = Depends(get_db)):
    """Per-interview voice override (e.g. from HR/admin settings). Empty values fall back to the
    calibrated defaults in voice_config.py. Returns the voice that will actually be used."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    fields = _validated_voice(voice_gender, voice_speaker, voice_pace)
    for name, value in fields.items():
        setattr(interview, name, value)
    db.commit()
    return {"id": interview.id,
            "voice": resolve_voice(interview.language, interview.voice_gender, interview.voice_speaker,
                                    interview.voice_pace).as_dict()}


@app.post("/v1/interviews/{interview_id}/progress", dependencies=[Depends(require_service_key)])
def record_progress(interview_id: str, question_index: int = Form(...), followup_count: int = Form(0),
                     small_talk_done: int = Form(0), phase: str = Form(""), stage: str = Form(""),
                     readiness: int = Form(0), db: Session = Depends(get_db)):
    """The agent reports where the interview is after every transition, so the server holds the
    authoritative progress and a restarted agent worker resumes instead of starting over. Progress
    only ever moves forward: a late write from a stale worker can't rewind a newer one."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if states.is_terminal(interview.status):
        raise HTTPException(409, "INTERVIEW_ALREADY_COMPLETED")
    current = interview.progress or {}
    prev_q = current.get("question_index", 0)
    stage = stage if stage in flow.STAGE_ORDER else ""
    stale = current and (
        question_index < prev_q
        or (question_index == prev_q and (small_talk_done < current.get("small_talk_done", 0)
                                          or followup_count < current.get("followup_count", 0)
                                          # the opening only moves forward too: a late write cannot send it back a stage
                                          or (stage and flow.stage_rank(stage) < flow.stage_rank(current.get("stage")))))
    )
    if stale:
        return {"accepted": False, "progress": current}
    interview.progress = {"question_index": max(0, question_index), "followup_count": max(0, followup_count),
                          "small_talk_done": max(0, small_talk_done), "phase": phase[:40], "stage": stage,
                          "readiness": 1 if readiness else 0}
    db.commit()
    return {"accepted": True, "progress": interview.progress}


@app.post("/v1/interviews/{interview_id}/tts-metadata", dependencies=[Depends(require_service_key)])
def record_tts_metadata(interview_id: str, metadata: str = Form(...), db: Session = Depends(get_db)):
    """Voice actually used + TTS delivery statistics (retries, reconnects, first-audio latency),
    merged into Interview.voice_used so audio problems are measurable per interview afterwards."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    try:
        data = json.loads(metadata)
    except ValueError:
        raise HTTPException(422, "metadata must be a JSON object")
    if not isinstance(data, dict) or len(metadata) > 4000:
        raise HTTPException(422, "metadata must be a small JSON object")
    interview.voice_used = {**(interview.voice_used or {}), **data}
    db.commit()
    return {"ok": True}


_PRE_START_STATES = (states.CREATED, states.PLANNED, states.READY)
TURN_DEDUPE_SECONDS = float(os.getenv("TURN_DEDUPE_SECONDS") or 4.0)


@app.post("/v1/interviews/{interview_id}/language")
def set_interview_language(interview_id: str, language: str = Form(...), x_agent_key: str | None = Header(default=None),
                           db: Session = Depends(get_db)):
    """A candidate picks their language on the join screen, before the interview begins. Once it is under way (or
    over) only the interviewer service may change it - an open endpoint here let anyone holding an interview id
    rewrite the language of a live session."""
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(422, f"language must be one of {sorted(SUPPORTED_LANGUAGES)}")
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if interview.allowed_languages and language not in interview.allowed_languages:
        raise HTTPException(422, "that language is not offered for this interview")
    if interview.status not in _PRE_START_STATES:
        require_service_key(x_agent_key)
    interview.language = language
    db.commit()
    return {"id": interview.id, "language": interview.language}


def _mint_token(room_name: str, identity: str, name: str) -> str:
    token = lk_api.AccessToken(LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
    token.with_identity(identity).with_name(name).with_grants(
        lk_api.VideoGrants(room_join=True, room=room_name)
    )
    return token.to_jwt()


async def _agent_already_active(lk, room_name: str) -> bool:
    """True if an interviewer agent is already running (or about to run) in this room.

    Every candidate-token request used to create ANOTHER dispatch, so a page refresh put two
    interviewers in one room - two voices speaking over each other. Checks LiveKit's own dispatch
    state instead of guessing. Fails open: if the state can't be read (room doesn't exist yet, or
    LiveKit is unreachable) it reports False, because a missing interviewer is worse than a rare
    duplicate - and the agent also refuses to run beside another agent (agent.py).
    """
    from livekit.protocol import agent as lk_agent
    try:
        dispatches = await lk.agent_dispatch.list_dispatch(room_name=room_name)
    except Exception:
        return False
    live = (lk_agent.JobStatus.JS_PENDING, lk_agent.JobStatus.JS_RUNNING)
    for dispatch in dispatches:
        if dispatch.agent_name != AGENT_NAME or dispatch.state.deleted_at:
            continue
        jobs = list(dispatch.state.jobs)
        if not jobs or any(job.state.status in live for job in jobs):
            return True
    return False


async def _ensure_agent_dispatched(room_name: str) -> bool:
    """Explicitly dispatch the interviewer agent to this room, exactly once. Without dispatch, a
    LiveKit Cloud project with the Agents feature enabled never routes a job to the worker (it
    silently sits idle waiting for a job that never comes).

    Returns True when an interviewer is (or will be) in the room. A failure is logged as an ERROR with
    the cause and retried once: swallowing it as a mild warning used to leave the candidate in an empty
    room with nothing in the logs to explain why no interviewer ever joined.
    """
    lk = lk_api.LiveKitAPI(LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
    try:
        for attempt in (1, 2):
            try:
                if await _agent_already_active(lk, room_name):
                    logger.info("agent already active in %s - not dispatching a second interviewer", room_name)
                    return True
                await lk.agent_dispatch.create_dispatch(
                    lk_api.CreateAgentDispatchRequest(agent_name=AGENT_NAME, room=room_name)
                )
                logger.info("dispatched agent %r to room %s", AGENT_NAME, room_name)
                return True
            except Exception as e:
                if "already exists" in str(e).lower():
                    return True
                logger.error("agent dispatch FAILED for room %s (attempt %d/2): %s: %s",
                             room_name, attempt, type(e).__name__, e)
                if attempt == 1:
                    await asyncio.sleep(0.6)
        return False
    finally:
        await lk.aclose()


@app.post("/v1/interviews/{interview_id}/candidate-token", dependencies=[Depends(require_service_key)])
async def candidate_token(interview_id: str, db: Session = Depends(get_db)):
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if states.is_terminal(interview.status):
        raise HTTPException(409, f"interview already {interview.status}")
    if interview.status == states.PLANNED:
        transition_interview(db, interview, states.READY, reason="candidate token issued")
    identity = f"candidate-{interview.candidate_id}"
    jwt = _mint_token(interview.room_name, identity, interview.candidate.name)
    dispatched = await _ensure_agent_dispatched(interview.room_name)
    return {"token": jwt, "url": LIVEKIT_URL, "room_name": interview.room_name, "agent_dispatched": dispatched}


@app.post("/v1/interviews/{interview_id}/start", dependencies=[Depends(require_service_key)])
def start_interview(interview_id: str, db: Session = Depends(get_db)):
    """Called by the agent worker once it actually joins the room and starts the session —
    marks the interview IN_PROGRESS so /complete has a real ACTIVE state to finalize from."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if interview.status == states.READY:
        transition_interview(db, interview, states.IN_PROGRESS, reason="agent session started")
    return {"id": interview.id, "status": interview.status, "generation_id": interview.generation_id}


@app.post("/v1/interviews/{interview_id}/turns", dependencies=[Depends(require_service_key)])
def record_turn(interview_id: str, question_id: str = Form(...), question_text: str = Form(""),
                 speaker: str = Form(...), text: str = Form(...), is_followup: bool = Form(False),
                 intent: str = Form(""), action: str = Form(""),
                 db: Session = Depends(get_db)):
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if states.is_terminal(interview.status):
        # Generation-fence enforcement (plan §2): a turn from a stale in-flight call must never
        # be persisted once the interview has ended.
        raise HTTPException(409, "INTERVIEW_ALREADY_COMPLETED")
    # Idempotent: the same line from the same speaker for the same question, a moment after the first write, is a retry
    # or a duplicated event - not a second turn. (A real repeat of an identical sentence is seconds apart or more.)
    previous = (db.query(InterviewTurn)
                .filter(InterviewTurn.interview_id == interview_id, InterviewTurn.question_id == question_id,
                        InterviewTurn.speaker == speaker)
                .order_by(InterviewTurn.started_at.desc()).first())
    if previous is not None and previous.text == text and previous.started_at and \
            (datetime.datetime.utcnow() - previous.started_at).total_seconds() <= TURN_DEDUPE_SECONDS:
        return {"id": previous.id, "duplicate": True}
    turn = InterviewTurn(interview_id=interview_id, question_id=question_id, question_text=question_text,
                         speaker=speaker, text=text, is_followup=int(is_followup),
                         intent=(intent[:40] or None), action=(action[:40] or None))
    db.add(turn)
    db.commit()
    return {"id": turn.id}


@app.post("/v1/interviews/{interview_id}/coverage-results", dependencies=[Depends(require_service_key)])
def record_coverage_result(interview_id: str, question_id: str = Form(...),
                            coverage_score: float = Form(...), covered_topics: str = Form("[]"),
                            missing_topics: str = Form("[]"), evaluation: str = Form(""),
                            action: str = Form(""), followup_count: int | None = Form(None),
                            db: Session = Depends(get_db)):
    try:
        evaluation_json = json.loads(evaluation) if evaluation else None
    except ValueError:
        evaluation_json = None
    cov = CoverageResult(
        interview_id=interview_id, question_id=question_id, coverage_score=coverage_score,
        covered_topics=json.loads(covered_topics), missing_topics=json.loads(missing_topics),
        evaluation=evaluation_json, action=(action[:40] or None), followup_count=followup_count,
    )
    db.add(cov)
    db.commit()
    return {"id": cov.id}


# Signals that count toward the three-flag policy (plan §12). Purely informational events
# (tab becoming visible again, fullscreen re-entered, a benign reconnect) are recorded for the
# audit trail but never increment the flag counter — only the "something went wrong" half of
# each event pair does.
_FLAG_WORTHY_EVENT_TYPES = {
    "TAB_HIDDEN", "FOCUS_LOST", "FULLSCREEN_EXIT", "CAMERA_OFF", "MICROPHONE_OFF",
    "FACE_NOT_DETECTED", "MULTIPLE_FACES",
}


@app.post("/v1/interviews/{interview_id}/integrity-events", dependencies=[Depends(require_service_key)])
def record_integrity_event(interview_id: str, event_type: str = Form(...), db: Session = Depends(get_db)):
    """Candidate frontend posts browser-observable signals here (visibilitychange,
    fullscreenchange, camera/mic state, etc — plan §12). These are signals, never proof of
    cheating on their own — kept as a separate `integrityEvent` record from any
    `policyDecision`, per the plan's explicit warning against converting one signal directly
    into a fraud verdict. This endpoint only tracks the count and reports the current policy
    tier; the caller (candidate app) decides how to react to `policy_action`.
    """
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    if states.is_terminal(interview.status):
        raise HTTPException(409, "INTERVIEW_ALREADY_COMPLETED")

    is_flag = event_type in _FLAG_WORTHY_EVENT_TYPES
    event = IntegrityEvent(interview_id=interview_id, event_type=event_type, counted_as_flag=int(is_flag))
    db.add(event)

    if is_flag:
        interview.integrity_flag_count += 1
    db.commit()

    max_flags = interview.max_integrity_flags or 0
    flag_count = interview.integrity_flag_count
    if max_flags <= 0 or flag_count == 0:
        policy_action = "none"
    elif flag_count >= max_flags:
        policy_action = "terminate"
    else:
        policy_action = "warning"

    return {
        "id": event.id, "flag_count": flag_count, "max_flags": max_flags,
        "policy_action": policy_action,
    }


@app.get("/v1/interviews/{interview_id}/integrity-events", dependencies=[Depends(require_service_key)])
def list_integrity_events(interview_id: str, db: Session = Depends(get_db)):
    events = (db.query(IntegrityEvent).filter(IntegrityEvent.interview_id == interview_id)
              .order_by(IntegrityEvent.created_at).all())
    return [{"id": e.id, "event_type": e.event_type, "counted_as_flag": bool(e.counted_as_flag),
             "created_at": e.created_at.isoformat()} for e in events]


@app.get("/v1/interviews/{interview_id}/transcript", dependencies=[Depends(require_service_key)])
def get_transcript(interview_id: str, db: Session = Depends(get_db)):
    turns = db.query(InterviewTurn).filter(InterviewTurn.interview_id == interview_id).order_by(InterviewTurn.started_at).all()
    return [{"question_id": t.question_id, "speaker": t.speaker, "text": t.text, "is_followup": bool(t.is_followup),
             "intent": t.intent, "action": t.action, "at": t.started_at.isoformat() if t.started_at else None}
            for t in turns]


def _run_scoring_job(interview_id: str, report_id: str):
    """Runs off the request thread (plan §7 — 'do not perform final scoring synchronously
    inside /complete'). Opens its own DB session since the request-scoped one from Depends(get_db)
    is closed by the time a FastAPI BackgroundTask actually runs.

    This is a pragmatic first step toward the plan's target (a real SQS queue + separate scoring
    worker process, so a crashed API process can't lose a queued job). A same-process background
    task is not durable across restarts — acceptable at current volume, and isolated behind this
    one function so swapping it for an SQS-publish + separate worker later doesn't touch any
    caller. Flagged explicitly as a scale follow-up in changes.md.
    """
    db = SessionLocal()
    try:
        interview = db.get(Interview, interview_id)
        report = db.get(Report, report_id)
        if not interview or not report:
            logger.error("scoring job: interview or report vanished (interview_id=%s report_id=%s)",
                         interview_id, report_id)
            return
        report.status = REPORT_PROCESSING
        db.commit()

        turns = db.query(InterviewTurn).filter(InterviewTurn.interview_id == interview_id).order_by(InterviewTurn.started_at).all()
        results = collect_question_results(interview.plan, turns, score_content=score_answer_content,
                                           score_communication=score_communication)
        per_question_scores = results["per_question_scores"]
        question_reports = results["question_reports"]

        agg = aggregate_final_score(per_question_scores, interview.role.competencies)

        overall = {}
        if results["answered"]:
            try:
                overall = generate_overall_summary(
                    interview.candidate.name, interview.role.name, agg["final_score"],
                    agg["competency_scores"], question_reports,
                )
            except Exception:
                logger.exception("overall summary generation failed")

        report.final_score = agg["final_score"]
        report.competency_scores = agg["competency_scores"]
        coverage_rows = [{"question_id": c.question_id, "followup_count": c.followup_count, "evaluation": c.evaluation}
                         for c in db.query(CoverageResult).filter(CoverageResult.interview_id == interview_id).all()]
        try:
            intelligence = build_intelligence(interview.plan, question_reports, coverage_rows,
                                              asked_ids=results["asked_ids"])
        except Exception:
            logger.exception("intelligence section failed; report is still produced")
            intelligence = {}
        # A hire/no-hire call needs enough evidence: thin interviews get "insufficient_data" instead.
        unasked_high = intelligence.get("unasked_high_priority") or []
        overall = guard_recommendation(overall, answered=results["answered"],
                                       assessed_share=agg.get("assessed_weight_share", 0.0), unasked_high=unasked_high)
        evaluation = evaluation_status(answered=results["answered"], asked=results["asked"],
                                       assessed_share=agg.get("assessed_weight_share", 0.0), unasked_high=unasked_high,
                                       ended_early=ended_early(turns))
        report.content = {
            "questions": question_reports, "candidate": interview.candidate.name,
            "role": interview.role.name, "overall": overall, "evaluation": evaluation,
            "assessed_weight_share": agg.get("assessed_weight_share"),
            "answered_questions": results["answered"], "asked_questions": results["asked"], **intelligence,
        }
        report.status = REPORT_READY
        db.commit()
    except Exception as e:
        logger.exception("scoring job failed for interview %s", interview_id)
        try:
            report = db.get(Report, report_id)
            if report:
                report.status = REPORT_FAILED
                report.error = str(e)
                db.commit()
        except Exception:
            logger.exception("failed to record scoring failure")
    finally:
        # The interview's own lifecycle completes once the live session ended, independent of
        # whether async scoring succeeds — a candidate should never see the interview itself
        # stuck "in progress" just because the scorer errored. Report.status carries the
        # separate PENDING/PROCESSING/READY/FAILED signal for the HR-facing report screen.
        try:
            interview = db.get(Interview, interview_id)
            if interview and interview.status == states.FINALIZING:
                transition_interview(db, interview, states.COMPLETED, reason="scoring job finished")
        except Exception:
            logger.exception("failed to transition interview to COMPLETED after scoring")
        db.close()


@app.post("/v1/interviews/{interview_id}/complete", dependencies=[Depends(require_service_key)])
def complete_interview(interview_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Idempotent by design (plan §3): a retried request (e.g. after a network blip on the
    agent's side) must return the already-queued/finalized result rather than schedule scoring a
    second time — running the LLM-backed scorer twice would double the cost and could produce a
    different report each time for the same interview.

    Returns immediately (plan §7): scoring runs in the background, and the caller polls
    GET /report for status (PENDING/PROCESSING/READY/FAILED) instead of blocking on it.
    """
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")

    if interview.status in (states.COMPLETED, states.FINALIZING):
        existing = db.query(Report).filter(Report.interview_id == interview_id).order_by(Report.id.desc()).first()
        if existing:
            return {"report_id": existing.id, "status": existing.status, "already_completed": True}
        # No report row yet (race with the request that's creating one) — nothing more to do;
        # the caller should poll GET /report.
        return {"report_id": None, "status": REPORT_PENDING, "already_completed": True}
    if states.is_terminal(interview.status):
        raise HTTPException(409, f"INTERVIEW_ALREADY_COMPLETED: status={interview.status}")

    try:
        # Generation fence: bump generation_id as part of the SAME atomic transition that
        # leaves ACTIVE, so any LLM/TTS call already in flight on the agent side (which
        # captured the pre-bump generation_id) can recognize it is now stale (plan §2).
        transition_interview(db, interview, states.FINALIZING, reason="completion requested",
                              bump_generation=True)
    except ConcurrentTransitionError:
        db.refresh(interview)
        # Someone else already moved it past ACTIVE in the same instant — re-enter this
        # handler's idempotent path instead of erroring.
        return complete_interview(interview_id, background_tasks, db)
    except states.InvalidTransition:
        # e.g. an interview that was created but never started (still PLANNED): there is nothing to
        # complete. A clean 409 instead of an unhandled 500.
        raise HTTPException(409, f"INTERVIEW_NOT_STARTED: status={interview.status}")

    report = Report(interview_id=interview_id, status=REPORT_PENDING)
    db.add(report)
    db.commit()
    background_tasks.add_task(_run_scoring_job, interview_id, report.id)
    return {"report_id": report.id, "status": report.status}


@app.get("/v1/interviews/{interview_id}/completion")
def get_completion_receipt(interview_id: str, db: Session = Depends(get_db)):
    """The candidate-facing result of finishing an interview: that it was submitted, and nothing evaluative.
    Scores, recommendations, evidence and rubrics are HR data and live behind /report (service key)."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "not found")
    submitted = states.is_terminal(interview.status) or interview.status in (states.FINALIZING, states.COMPLETED)
    return {"interview_id": interview.id, "submitted": submitted,
            "message": ("Thank you. Your interview has been submitted and will be reviewed by the hiring team."
                        if submitted else "Your interview is still in progress.")}


@app.post("/v1/interviews/{interview_id}/rescore", dependencies=[Depends(require_service_key)])
def rescore_interview(interview_id: str, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    """Build the report again from the saved conversation - for a report that FAILED, or was scored while the
    language model was unavailable. Only an interview whose session is over can be rescored, and it never
    touches the transcript, so it is safe to call twice (a report that is already being built is left alone)."""
    interview = db.get(Interview, interview_id)
    if not interview:
        raise HTTPException(404, "interview not found")
    if interview.status not in (states.FINALIZING, states.COMPLETED):
        raise HTTPException(409, "the interview has not finished yet")
    report = db.query(Report).filter(Report.interview_id == interview_id).order_by(Report.id.desc()).first()
    if report and report.status in (REPORT_PENDING, REPORT_PROCESSING):
        return {"report_id": report.id, "status": report.status, "already_running": True}
    if not report:
        raise HTTPException(404, "no report to rebuild")
    report.status = REPORT_PENDING
    report.error = None
    db.commit()
    background_tasks.add_task(_run_scoring_job, interview_id, report.id)
    return {"report_id": report.id, "status": REPORT_PENDING}


@app.get("/v1/interviews/{interview_id}/report", dependencies=[Depends(require_service_key)])
def get_report(interview_id: str, db: Session = Depends(get_db)):
    """HR-facing evaluation report. Authenticated service-to-service: the HR backend authorises the HR user (role,
    organisation, ownership) and then calls this. Never reachable from a candidate's browser."""
    report = db.query(Report).filter(Report.interview_id == interview_id).order_by(Report.id.desc()).first()
    if not report:
        raise HTTPException(404, "no report yet")
    interview = db.get(Interview, interview_id)
    evaluation = (report.content or {}).get("evaluation") or {}
    return {
        # `status` is kept for existing consumers and means REPORT GENERATION (PENDING/PROCESSING/READY/FAILED). It
        # says nothing about the interview or how much evidence the evaluation rests on - the explicit fields do.
        "status": report.status,
        "report_status": report.status,
        "interview_status": interview.status if interview else None,
        "evaluation_status": evaluation.get("status"),
        "final_score": report.final_score,
        "competency_scores": report.competency_scores,
        "content": report.content,
        "error": report.error,
    }
