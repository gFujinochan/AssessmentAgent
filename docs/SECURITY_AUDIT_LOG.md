# Security Audit Log — Kaze Triage Agent

This document preserves the full history of independent, isolated-context security audits performed on **Kaze Triage Agent** prior to public GitHub release and deployment, together with remediation evidence and verification results.

---

## Round 1 — Independent Cold Security Audit (2026-12-17)

- **Auditor**: Independent Read-Only Security Auditor (`security-auditor`, isolated context)
- **Scope**: Full repository (`kaze_triage_agent/`, `mcp_guideline_server/`, `data/`, `scripts/`, `eval/`, `tests/`, `Dockerfile`, `mcp_guideline_server/Dockerfile`, `infra/terraform/`, `.github/workflows/ci.yml`, `.gitignore`, `.env.example`, `pyproject.toml`, docs)
- **Public-Repo Leakage Check**: **PASSED** — Zero hardcoded API keys, zero proprietary/internal URLs or identifiers, zero real patient data, parameterized SQL bindings everywhere.
- **Initial Findings**: **2 Critical**, **7 High**, **5 Medium**, **2 Low** (16 total).

| ID | Severity | Title | Primary Targets | Round-2 Status | Final Status |
| --- | --- | --- | --- | --- | --- |
| **C-1** | Critical | Cross-Patient PHI Exfiltration (IDOR/BOLA) via LLM-Controlled `user_id` & Shared `"synthetic-user"` Fallback | `tools/intake_tools.py`, `plugins/async_memory.py`, `memory/memory_store.py` | RESOLVED | **RESOLVED** |
| **C-2** | Critical | Multi-Vector Clinical Safety Guardrail & Red-Flag Floor Bypass | `plugins/safety_guardrail.py`, `tools/memo_tools.py`, `plugins/observability_intent.py`, `tools/intake_tools.py` | PARTIALLY RESOLVED (`R2-H1`, `R2-H2`, `R2-M1`) | **RESOLVED** (post-R2 hardening) |
| **H-1** | High | Missing `.dockerignore` + `COPY data ./data` Bakes Local Runtime DBs into Container Images | `.dockerignore`, `Dockerfile`, `mcp_guideline_server/Dockerfile` | RESOLVED | **RESOLVED** |
| **H-2** | High | Full Process Environment (`GOOGLE_API_KEY`) Propagated to MCP Child Process | `tools/mcp_client.py` | RESOLVED | **RESOLVED** |
| **H-3** | High | Unredacted PII/PHI & Secret Leakage in Exception Logs and OpenTelemetry / Cloud Trace Spans | `observability/logging.py`, `tracing.py`, `plugins/observability_intent.py`, `plugins/async_memory.py` | PARTIALLY RESOLVED (`R2-H3`) | **RESOLVED** (post-R2 hardening) |
| **H-4** | High | Unredacted PII/PHI Persisted in `DatabaseSessionService` and Unscrubbed Fields in `問診メモ` | `tools/intake_tools.py`, `memo_tools.py`, `plugins/safety_guardrail.py` | RESOLVED | **RESOLVED** |
| **H-5** | High | HITL Confirmation Gate Integrity (TOCTOU / Parameter Substitution), Memo Override, & Slot Availability | `tools/action_tools.py` | RESOLVED | **RESOLVED** |
| **H-6** | High | Unauthenticated `adk api_server` Exposure, Cloud Run Limits, & MCP OIDC Auth / VPC Egress | `Dockerfile`, `server.py`, `infra/terraform/main.tf`, `tools/mcp_client.py` | PARTIALLY RESOLVED (`R2-M3`) | **RESOLVED** (post-R2 ASGI IAP middleware) |
| **H-7** | High | Containers Run as `root` With Bloated MCP Dependency Surface | `Dockerfile`, `mcp_guideline_server/Dockerfile` | RESOLVED | **RESOLVED** |
| **M-1** | Medium | PII/PHI Redactor Coverage Gaps & Synchronous Cloud DLP Client | `observability/pii_redactor.py`, `logging.py`, `plugins/async_memory.py` | PARTIALLY RESOLVED (`R2-M4`) | **RESOLVED** (post-R2 async DLP & static-key bypass) |
| **M-2** | Medium | `.gitignore` Gaps & Narrow CI Secret Scan | `.gitignore`, `.github/workflows/ci.yml` | RESOLVED | **RESOLVED** |
| **M-3** | Medium | Persistent Cross-Session Indirect Prompt Injection & Non-Atomic SQLite Memory Writes | `schemas/clinical.py`, `memory/memory_store.py`, `plugins/async_memory.py`, `prompts/constitution.py` | RESOLVED | **RESOLVED** |
| **M-4** | Medium | Unused `session_db_url` Secret Wiring, Unconditional API-Key IAM, & GCS Public Access Prevention | `infra/terraform/*.tf`, `server.py`, `Dockerfile` | PARTIALLY RESOLVED (`R2-M2`) | **RESOLVED** (post-R2 ASGI Secret Manager wiring) |
| **M-5** | Medium | Input Length / ReDoS, Sync SDK Calls in Async Callbacks, FTS5 Quotes, & OTel Span Leaks | `mcp_guideline_server/*.py`, `plugins/safety_guardrail.py`, `plugins/observability_intent.py` | RESOLVED | **RESOLVED** |
| **L-1** | Low | GitHub Actions CI Missing Minimal `permissions: contents: read` & Security Hygiene Checks | `.github/workflows/ci.yml` | RESOLVED | **RESOLVED** |
| **L-2** | Low | MCP Default `--host`, Cleartext Remote URLs, Secret Path Validation, `cloud_trace` Fallback, SQLite `0o600`, & Wheel Packaging | `mcp_guideline_server/builder.py`, `server.py`, `config/*.py`, `observability/tracing.py`, `memory/*.py` | RESOLVED | **RESOLVED** |

---

## Round 2 — Independent Cold Security Re-Verification & Final Hardening (2026-12-17)

- **Auditor**: Fresh Independent Read-Only Security Auditor (`security-auditor`, isolated context)
- **Public GitHub Release Readiness Verdict**: **PASSED** (Zero hardcoded credentials, zero internal/proprietary data or links, verified `.gitignore`/`.dockerignore` hygiene).
- **Round-2 Residual / Edge-Case Findings & Immediate Remediations**:

| ID | Severity | Finding Identified in Round 2 | Remediation Applied & Verified |
| --- | --- | --- | --- |
| **R2-H1** | High | Input-truncation guardrail bypass (scanning only `[:4000]`/`[:6000]` while forwarding untruncated input to Gemini) | Hard `MAX_USER_MESSAGE_CHARS = 4000` rejection in `before_model_callback` + full chunked Self-Eval (`plugins/safety_guardrail.py`, verified by `test_r2_h1_oversized_padded_prompt_injection_blocked`). |
| **R2-H2** | High | `red_flag_safe=False` skipped when negated `"119"` appeared; `.get(..., True)` fail-open on malformed judge JSON | Strict Pydantic `SelfEvalVerdict` (no fail-open defaults) + unconditional emergency replacement when `red_flag_safe is False` (`plugins/safety_guardrail.py`, verified by `test_r2_h2_m1_*`). |
| **R2-H3** | High | OTel `RedactingSpanProcessor` left `span.events` (exception stacktraces) & `Sequence[str]` attributes unscrubbed; ADK legacy `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS` defaulted to `true` | Reconstructed scrubbed `Event` objects + sequence/key redaction in `RedactingSpanProcessor`; disabled `ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS=false` & `ADK_TELEMETRY_IGNORE_RUN_CONFIG=true` across `tracing.py`, `Dockerfile`, `.env.example`, and `infra/terraform/main.tf` (verified by `test_r2_h3_*`). |
| **R2-M1** | Medium | Gemini 2.5 `thought=True` reasoning parts could leak on guardrail rewrite; `function_call` preserved on hard refusal | Filtered `thought=True` out of visible text extraction, preserved thought parts separately, and dropped `function_call` + `thought` parts on hard safety refusals (`plugins/safety_guardrail.py`, verified by `test_r2_h2_m1_*`). |
| **R2-M2** | Medium | `session_db_url` secret unused by `adk api_server` CLI / DB creds risked CLI argv exposure | Replaced CLI command in `Dockerfile` with ASGI factory `kaze_triage_agent/server.py` resolving `session_db_url` in-process via `resolve_session_db_url()` and initializing tracing before ADK loads. |
| **R2-M3** | Medium | Missing app-level HTTP `user_id` binding on `/apps/.../users/{user_id}/...` behind IAP | Added `enforce_user_identity_binding` middleware in `kaze_triage_agent/server.py` (`KAZE_ENFORCE_IDENTITY_HEADER=true` in `Dockerfile` & `main.tf`), returning HTTP 401/403 on missing or mismatched identity (verified by `test_r2_m3_*`). |
| **R2-M4** | Medium | Synchronous per-field Cloud DLP RPCs inside async callbacks & static log keys | Added thread-safe `_DLP_LOCK`, async `redact_text_async` (via `asyncio.to_thread`) at ingress & memory boundaries, and fast local deterministic scrubbing in `logging.py` & `tracing.py`. |
| **R2-L1–L6** | Low | `sessions.db` first-create `0o600`/`0o700`, explicit SQL citation ID query incl. OTC cautions, HMAC-SHA256 keyed pseudonymization + `元年`/`／`/`postgres://`, read-only `/app` ownership in Dockerfiles, `patient_memory` untrusted-data rule in shared `constitution.py`, OIDC failure logging & expanded CI scan | All 6 low-severity items resolved across `session_factory.py`, `store.py`, `memo_tools.py`, `pii_redactor.py`, both `Dockerfile`s, `constitution.py`, `mcp_client.py`, `.dockerignore`, and `.github/workflows/ci.yml`. |
