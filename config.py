import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY", "")
LIVEKIT_URL = os.getenv("LIVEKIT_URL", "")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "")
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./workmate.db")
# Render/Heroku-style hosts hand out "postgres://" connection strings, but SQLAlchemy 2.x with
# psycopg2 requires the "postgresql://" scheme — rewrite rather than making every deploy target
# remember this.
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
# Shared secret for service-to-service auth between the agent worker (agent.py) and this API
# (api.py). Unset by default so local dev keeps working without extra config; set it before
# exposing the API beyond localhost — see api.py's require_service_key().
AGENT_SERVICE_KEY = os.getenv("AGENT_SERVICE_KEY", "")
# Name the worker registers under in LiveKit and the API dispatches to. Change it only to run a second,
# separate worker (e.g. a test one) against the same LiveKit project without stealing production jobs.
AGENT_NAME = os.getenv("AGENT_NAME", "workmate-interviewer")
TTS_PROVIDER = os.getenv("TTS_PROVIDER", "edge").lower()
TTS_VOICE = os.getenv("TTS_VOICE", "aditya")
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
# The two voice providers an admin can choose between (see voice_settings.py). The saved admin setting wins;
# DEFAULT_VOICE_PROVIDER (else TTS_PROVIDER when it is one of the two, else sarvam) is only the initial value.
# Follow the candidate's spoken language automatically (speech recognition auto-detects, and the interview switches to Hindi /
# Hinglish / English when they clearly do). Set AUTO_LANGUAGE=false to go back to one fixed language per interview.
# A short opening ("Hi <name>, I'm <interviewer>, I'll be conducting your <role> interview at <company>. Can we begin?") and
# straight to the questions. QUICK_OPENING=false restores the long introduction, doubts round and spoken environment check.
QUICK_OPENING = os.getenv("QUICK_OPENING", "true").lower() not in ("false", "0", "no", "off")
# The model-written one-sentence lead-in before each next question costs an extra LLM call (~0.6 s) every turn. Off by default:
# a short fixed acknowledgement is used instead. LEADIN_LLM=true brings the model-written one back.
LEADIN_LLM = os.getenv("LEADIN_LLM", "false").lower() in ("true", "1", "yes", "on")
# Speech recognition: groq (Whisper, batch - the default) or elevenlabs (Scribe v2 Realtime, streaming partial words).
# Default: Scribe when an ElevenLabs key is configured (live: final transcript ~0.4-0.6 s after speech ends vs 1.2-2.2 s for Whisper),
# otherwise Whisper. STT_PROVIDER=groq forces Whisper.
STT_PROVIDER = os.getenv("STT_PROVIDER") or ("elevenlabs" if ELEVENLABS_API_KEY else "groq")
STT_PROVIDER = STT_PROVIDER.lower()
ELEVENLABS_STT_MODEL = os.getenv("ELEVENLABS_STT_MODEL", "scribe_v2_realtime")
# Background voice cancellation (LiveKit Cloud): removes other people talking behind the candidate, not just steady noise.
# "bvc" (default) | "nc" (plain noise cancellation) | "off".
NOISE_CANCELLATION = os.getenv("NOISE_CANCELLATION", "bvc").lower()
AUTO_LANGUAGE = os.getenv("AUTO_LANGUAGE", "true").lower() not in ("false", "0", "no", "off")
DEFAULT_VOICE_PROVIDER = os.getenv("DEFAULT_VOICE_PROVIDER", "").lower()
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")        # empty = the plugin's default voice
# Optional voices per interviewer gender (the interviewer is named Aarav / Aarvi accordingly); each falls back to ELEVENLABS_VOICE_ID.
ELEVENLABS_VOICE_ID_MALE = os.getenv("ELEVENLABS_VOICE_ID_MALE", "")
ELEVENLABS_VOICE_ID_FEMALE = os.getenv("ELEVENLABS_VOICE_ID_FEMALE", "")
ELEVENLABS_MODEL = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5")
# Eleven v3 / v4 only: 0.0 (most expressive) to 1.0 (most consistent). Higher keeps the accent and delivery the same from one
# sentence to the next; empty = ElevenLabs' own default (0.5).
ELEVENLABS_STABILITY = float(os.getenv("ELEVENLABS_STABILITY") or 0) if (os.getenv("ELEVENLABS_STABILITY") or "").strip() else None
# Optional ElevenLabs pronunciation dictionary (technical terms, product and company names, acronyms). Both values
# come from the dictionary created in the ElevenLabs dashboard; with either missing, none is used.
ELEVENLABS_PRONUNCIATION_DICTIONARY_ID = os.getenv("ELEVENLABS_PRONUNCIATION_DICTIONARY_ID", "")
ELEVENLABS_PRONUNCIATION_VERSION_ID = os.getenv("ELEVENLABS_PRONUNCIATION_VERSION_ID", "")
# Opt-in only: when the chosen provider fails, speak with Edge TTS instead of staying silent. OFF by default:
# a provider failure is reported, never silently handed to a different provider.
VOICE_PROVIDER_FALLBACK = os.getenv("VOICE_PROVIDER_FALLBACK", "").lower()
# Voice settings (speaker, pace, language code, sample rate) live in voice_config.py, calibrated per
# speaker; override with TTS_SPEAKER_OVERRIDE / TTS_PACE_OVERRIDE / TTS_GENDER / TTS_SAMPLE_RATE.



