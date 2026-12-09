# AIVoiceAgent Java Dialogue Adapter (opt-in, direct S2S)

This feature is **disabled unless** `AIVOICEAGENT_JAVA_BASE_URL` is supplied to the S2S server. No built-in model routes or existing demo configs are changed by default.

## How it works

1. Authenticated Java API creates Chat -> Service -> Live; only the initial Live POST returns a 43-character expiring `realtimeToken`.
2. H5 starts its S2S Realtime WebSocket with `?aivoiceagent_token=<realtimeToken>` or WebRTC offer with the same query parameter (the current demo proxy preserves query strings). **Demo only**: avoid query-based credentials outside loopback HTTPS/WSS testing.
3. On connection S2S POSTs `Authorization: Bearer <token>` to Java `/api/v1/internal/live/verify`; rejects invalid sessions *before* claiming a pipeline slot.
4. S2S binds this token to the server-side Realtime RuntimeConfig (not to mutable `session.update`).
5. The Chat Completions LLM backend forwards the bound bearer + response key to Java `/v1/chat/completions`. It cannot send credentials to other LLM endpoints in this mode.
6. Java uses authoritative Chat history and final user text only, calls local Ollama and streams OpenAI Chat Completion SSE back to S2S for its unchanged TTS stage. User transcript and successfully completed answer are saved to Java.
7. Interrupting the speech closes a model response stream; Java marks incomplete/cancelled turns instead of storing incomplete assistant text. **Stopping remote Ollama compute is not fully verified yet.**

## Startup 401: no fixed token required

If S2S logs `Warming up ChatCompletionsApiModelHandler` followed by
`401 INVALID_LIVE_TOKEN` when its model endpoint is the Java service, **the
adapter did not activate in that S2S process**. The LLM warmup has no user
Live, so it must be skipped; it must never use a fixed administrator token.

Run these from the **same terminal** that launches S2S:

```bash
export AIVOICEAGENT_JAVA_BASE_URL=http://127.0.0.1:8080
python -c 'from speech_to_speech.api.openai_realtime.aivoiceagent_binding import enabled; print("AIVoiceAgent enabled:", enabled())'
```

The result must be `True`; the expected log is `Skipping unbound Chat
Completions warmup in AIVoiceAgent mode`. Use the same Python executable/
virtualenv as the running `speech-to-speech` command if you have multiple
venvs. Confirm the installed handler file points at this Fork with:

```bash
python -c 'import speech_to_speech.LLM.chat_completions_language_model as m; print(m.__file__)'
```

`AIVOICEAGENT_JAVA_BASE_URL` is the Java origin **without** `/v1`;
`--responses_api_base_url` includes `/v1`.

A Live bearer is issued at Java `POST /api/v1/services/{id}/lives`, and used
only in the H5 real-time handshake and subsequent scoped S2S→Java requests.
It is not a machine-wide model API key.

## S2S launch configuration

```bash
# First start the Java backend in 'demo' profile with AIVOICEAGENT_DEMO_USERNAME/
# PASSWORD, and create Chat, Service, Live via REST as documented in the
# private project. Ollama stays local at 127.0.0.1:11434.

export AIVOICEAGENT_JAVA_BASE_URL=http://127.0.0.1:8080
# Run the S2S server from this fork, not an older installed package.
uv run speech-to-speech serve \
  --llm_backend chat-completions \
  --model_name aivoiceagent \
  --responses_api_base_url http://127.0.0.1:8080/v1 \
  --responses_api_api_key none \
  --no_compact_history
```

The Chat Completions startup warmup is skipped in this explicitly enabled mode because no authenticated Live yet exists. **The global S2S CLI default is `compact_history=True`, but Java is authoritative for Chat history.** The S2S AIVoiceAgent adapter automatically disables S2S-local compaction even when the default is enabled, avoiding any unauthenticated background summarization requests. For older checked-out versions, add `--no_compact_history` as a safe immediate workaround (also shown above). Keep existing ASR and TTS parameters for the validated Mac MLX-Audio endpoints.

## H5 demo

Example *single-user local* demo configuration (not production):

```bash
export SPEECH_TO_SPEECH_URL="ws://127.0.0.1:8765/v1/realtime?aivoiceagent_token=<token>"
uv run uvicorn --app-dir demo server:app --port 7860 --host 127.0.0.1
```

The demo's WebSocket connects to the configured URL and its WebRTC SDP proxy preserves the query string when constructing `/v1/realtime/calls`. `STARTUP_GREETING=` is recommended to avoid persisting hidden demo greeting instructions as a user utterance.

**Privacy caveat:** The demo exposes `SPEECH_TO_SPEECH_URL` via `/api/config`. Keep this POC bound to loopback; never use this deployment strategy on a shared host. Production requires a dedicated H5 auth integration, header/subprotocol credentials, HTTPS/WSS, token rotation, multi-device ownership checks and transport revocation.

## Unimplemented / planned

- Proper Java↔S2S media-session lifecycle callbacks, transport teardown, playback acknowledgements and end-to-end cancellation.
- Partner engines, knowledge API, Laya decisions, STACS policy approval, ticket creation and human FreeSWITCH routing.
- Production load capacity, personal data compliance, identity provider integration, on-prem Kylin ARM64.

## Chinese synthesis text frontend (in-process)

The six S2S integration files now contain the previously reviewed adapter. No deployment-time patch or separate HTTP process is required. The shared implementation and the independent HTTP service remain in the private voice-solution repository to keep one processing core. Install its pinned package into the same Python environment as S2S (from an authorized local checkout of voice-solution at commit `396cd564f0d016f14cdfdcc5606493a971e34bdc`):

```sh
python -m pip install '/absolute/path/to/voice-solution/runtime/speech_frontend[wetext,pinyin]'
export AIVOICEAGENT_JAVA_BASE_URL=http://127.0.0.1:8080
export AIVOICEAGENT_SPEECH_FRONTEND_ENABLED=1
export AIVOICEAGENT_SPEECH_TTS_PROVIDER=QWEN3_TTS
```

For the dependency-free builtin normalizer omit extras. Publish the pronunciation dictionary in the Java management console and start a new Live. WS/WebRTC bind the immutable snapshot from Java's existing authenticated Live verification. No per-sentence Java requests. The frontend is off by default; remove the enable flag to retain the existing path. This integration is for the Java Chat Completions adapter; it does not alter partner-generated audio or guarantee Qwen phoneme control. Existing running sessions must be ended before restarting the S2S process.

Integration provenance: voice-solution PR #17, commit `396cd564f0d016f14cdfdcc5606493a971e34bdc`; original reviewed S2S base `95aa89a60fb31d6a29487ba0c4fce7997eb40090`. The shared Python package is intentionally not copied into this public fork. The existing Java-bound test/patch baseline was tested previously; this commit verifies the six original blob hashes and applies the exact reviewed hunks. New full runtime tests have not been run on this environment.
