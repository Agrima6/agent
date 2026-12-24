# Interview smoothness audit (tester findings, then fixes)

Complaint: the AI interviewer starts with a very long speech, reacts late to what the candidate says, talks over
them, and feels sluggish - even after buying the ElevenLabs plan.

Labels: **CONFIRMED** = read in our code or in the installed LiveKit 1.7.0 / plugin source. **MEASURED** = from
`LATENCY_AND_VOICE_FIXES.md` (real calls). **UNVERIFIED** = needs a live call and logs; not claimed.

## 0. Where the time goes in one turn (before the fixes)

```
candidate stops talking
  + 2.0 s   end-of-turn wait (TURN_MIN_DELAY_S default 2.0)                       CONFIRMED  agent.py
  + 0.3 s   Groq Whisper (batch, only starts when the speech segment ends)        MEASURED
  + 1.0 s   judge LLM (gpt-oss-120b)                                               MEASURED
  + 0.6 s   "lead-in" LLM call that only adds a polite first sentence             CONFIRMED  composer._compose_next
  + 0.5 s   TTS first audio                                                        MEASURED
  = about 4.4 s of silence after every answer
```
ElevenLabs is only the voice (the last 0.5 s). It is not the cause of the lag, so the plan upgrade cannot fix it.

## 1. Findings

| # | Sev | Finding | Evidence | Status |
|---|---|---|---|---|
| S1 | P0 | **The opening is five exchanges long.** A 70-90 word introduction (CV remarks, experience, plan, "anything to clarify?"), then a doubts round, then a readiness round, then 1-2 CV questions, then a spoken "quiet place?" environment check - and only then the first real question. | `refusals.introduction`, `conductor.start/_preflight_turn/_advance_and_ask` | **Fixed** (F1) |
| S2 | P0 | **2.0 s of silence is required after every answer** before the interviewer may reply. | `TURN_MIN_DELAY_S` default 2.0 in `agent.py` | **Fixed** (F2) |
| S3 | P0 | **The candidate cannot interrupt promptly.** Interruption needs `min_words: 2` of transcript while the interviewer is speaking, but Groq Whisper is batch: no words exist until the candidate's speech segment is over. So the interviewer keeps talking over a candidate who starts speaking, and only reacts after they stop. In addition `min_duration` was 1.0 s. | `agent_activity.py:2052-2058` reads `_audio_recognition._current_transcript` (empty for batch STT); `TURN_HANDLING["interruption"]` | **Fixed** (F3) |
| S4 | P1 | **A whole extra LLM call per turn for a courtesy sentence.** After a good answer the composer asks the model for a one-sentence "lead-in" before the next question; the question itself is fixed text. Adds ~0.6 s every turn. | `composer._compose_next` (`MENTIONED_CONCEPTS` branch) | **Fixed** (F4) |
| S5 | P1 | **STT is batch.** Even ElevenLabs Scribe v2 Realtime (included in the plan we pay for) is not used; transcription cannot start before the sentence ends and there are no partial words (see S3). | `agent.py: lk_groq.STT(...)` | **Fixed** (F5): Scribe is the default when an ElevenLabs key exists |
| S6 | P1 | The interviewer's name and company were not in the introduction (only the role), so the introduction had to compensate with filler. The drive's organization was never sent to the agent. | `agentServiceClient.createInterview`, `api._agent_view` | **Fixed** (F1) |
| S7 | P2 | Sarvam voices are calibrated *slow* (ratan pace 0.70, 149 wpm) so the whole conversation feels unhurried. A product decision, not a bug; left as is, documented. | `voice_config.CALIBRATION` | Note |
| S8 | P2 | Judge model (gpt-oss-120b, ~1 s) is the largest remaining fixed cost. The faster 20b model changed a verdict on a confidently-wrong answer (tested earlier), so it is not adopted. | `LATENCY_AND_VOICE_FIXES.md` F7 | Not changed |
| S9 | P2 | Hard checks (language/script guards, intent classifier, injection patterns, duplicate-turn guard) are in-process regex/state code - they add milliseconds, not seconds. Not a cause of lag. | `interaction_guard.py`, `language_policy.py` | Cleared |
| S10 | P2 | Dev machine is memory-starved (documented earlier); production is a different box. | `LATENCY_AND_VOICE_FIXES.md` section 3 | Note |

## 2. Fix plan and result

* **F1 Short opening.** `Hi <name>, I'm <Aarav>, and today I'll be conducting your interview for <role> at <company>. Can we begin?`
  Then straight to the questions on "yes". Doubts are still answered if the candidate asks ("how long is it?") but are no
  longer offered, the CV paragraph and the spoken environment check are gone. `QUICK_OPENING=false` restores the old flow.
* **F2 Faster hand-over.** `TURN_MIN_DELAY_S` 2.0 -> 1.0, `TURN_MAX_DELAY_S` 6.0 -> 3.5. The on-device end-of-turn model
  still holds the turn open for an unfinished sentence (up to 4 s), so a thinking pause is not cut off.
* **F3 Real barge-in.** Interruption is decided by speech duration (0.6 s) instead of word count when the STT is batch;
  with streaming STT (ElevenLabs Scribe) the word check stays (1 word).
* **F4 No courtesy LLM call.** The lead-in call is off by default (`LEADIN_LLM=true` brings it back) and replaced by a short
  fixed acknowledgement ("Thanks.", "Got it.", ...), so the reply starts a model call sooner.
* **F5 ElevenLabs Scribe v2 Realtime (default when the key exists).** Streams words while the candidate speaks, so barge-in and
  end-of-turn react earlier; `STT_PROVIDER=groq` goes back to Whisper.

Measured live (section 2b): the reply starts 2-4 s after the last word, down from 4.2-9 s. The remaining time is the judge call
(1-2.7 s on Groq) plus about 0.5 s of voice.

## 2b. Live test results (real LiveKit room, real Groq / ElevenLabs, a bot candidate speaking synthesised audio)

Setup: local API + agent worker (separate agent name, separate database) against the real LiveKit and provider accounts;
the bot joins, answers by voice and measures. `turn_trace` lines come from the agent itself.

| Measurement | Result |
|---|---|
| Opening, join -> end of the introduction | 16-20 s (was a 35 s+ speech and four more exchanges) |
| "Yes" -> first question starts | 1.9 s (no model call in that turn) |
| Groq Whisper, call time after speech ends | 1.2-2.2 s (the old 0.3 s figure did not hold on this network) |
| ElevenLabs Scribe v2 Realtime, final after speech ends | 0.35-0.6 s; transcripts equal or better (Hindi, Hinglish) |
| Judge, gpt-oss-120b | 1.1-3.8 s; gpt-oss-20b 0.9-1.5 s, same verdicts on all golden scenarios |
| Real turn (Scribe): stt 0.55-0.74 s + commit ~0.7 s + judge 1.0-2.7 s + TTS first audio ~0.48 s | reply starts 2-4 s after the last word (was 4.2-9 s) |

Bugs found only by the live run, all fixed:

| # | Finding | Fix |
|---|---|---|
| L1 | Scribe with its default manual commit finalised the candidate's first answer ~28 s late (the interviewer then asked "are you ready?" again). | Server-side VAD commit (`STT_SILENCE_S`, 0.6 s). |
| L2 | Scribe auto-detected a short Hindi "haan, shuru karte hain" as Russian. | Language is pinned to the interview's and re-pointed on a language switch (`retarget_scribe`). |
| L3 | A 0.7 s end-of-turn wait cut the candidate off between two sentences and the interviewer talked over the rest. | 1.0 s / 3.5 s. |
| L4 | gpt-oss-120b judge latency spikes (3.8 s). | Judge defaults to gpt-oss-20b (`JUDGE_MODEL` overrides). |

`eval_live.py` reports 8/10 on every model; the two "failures" ("I don't know", a 40x repeated sentence) are stale expectations in the
script (the guard answers them before the judge, by design), not interviewer bugs.

## 3. How to verify after deploy

```bash
grep -a turn_trace /private/tmp/worker.log | tail -20     # or the pm2/docker log of the agent
```
Targets: `ttfa_ms` under ~2500 for a normal answer; the first question starts within ~15 s of the candidate joining
(introduction is ~12 s of speech).

## 4. Still open (needs live data, not guessable)

* Real `stt_final_ms` / `turn_commit_ms` on the production box.
* Whether Scribe v2 Realtime beats Groq Whisper on Indian-accented English/Hindi - compare a few interviews.
* Judge latency under load (rate limits). The fallback provider is already in place.
