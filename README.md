# Kaze Triage Agent

**Kaze Triage Agent** is a production-grade, synthetic **Cold & Upper Respiratory Symptom Triage and Care-Navigation Multi-Agent System** built with **Google Agent Development Kit (ADK) on Python**. It conducts empathetic, interactive Japanese symptom intake (`更問い`), performs deterministic red-flag screening and curated public-guideline retrieval via a dedicated **Model Context Protocol (MCP) Server**, and demonstrates end-to-end **AgentOps** engineering across safety guardrails, Dual Human-in-the-Loop (HITL) confirmations, observability with PII/PHI redaction, automated evaluations, and Terraform Infrastructure as Code.

> **Clinical & Open-Source Disclaimer**: This repository is a strictly synthetic, educational prototype built for AgentOps reference and evaluation. It is **not** a medical device, does not perform medical diagnosis, and does not prescribe medications. All guideline records, clinic schedules, and alert endpoints are curated public-reference or synthetic fixtures.

---

## Architecture Overview

```mermaid
flowchart TD
    User["End User (Japanese Dialogue)"] --> App["ADK App: kaze_triage_agent<br/>ResumabilityConfig + EventsCompactionConfig"]

    subgraph Plugins["Global ADK BasePlugins"]
        P1["ClinicalSafetyGuardrailPlugin<br/>Prompt Injection / Model Armor + Non-Diagnostic + Self-Eval"]
        P2["ObservabilityAndIntentPlugin<br/>PII/PHI Redaction + structlog JSON + Intent vs Outcome + OpenTelemetry"]
        P3["AsyncMemoryConsolidationPlugin<br/>Non-blocking asyncio Background Profile Persistence"]
    end

    App --- Plugins
    App --> Coord["kaze_triage_coordinator (gemini-3.5-flash-lite)<br/>Interactive Intake Loop & Completeness Gate"]
    Coord --> Intake["symptom_intake_specialist (gemini-3.5-flash-lite)<br/>Structured Intake + Deterministic Red-Flag Screening"]
    Coord --> Triage["guideline_triage_reasoner (gemini-3.8-flash)<br/>Multi-Factor Guideline Synthesis + Japanese 問診メモ"]
    Coord --> Action["care_action_executor (gemini-3.5-flash-lite)<br/>Clinic Search + Dual HITL Confirmation Gates"]

    Intake & Triage --> MCP["mcp_guideline_server (FastMCP · stdio / Streamable HTTP)"]
    MCP --> GDB[("Pre-Indexed Guideline DB<br/>SQLite FTS5 + Embeddings / Vertex AI Search")]

    Action --> HITL1{"HITL Gate #1<br/>Telehealth Booking"}
    Action --> HITL2{"HITL Gate #2<br/>Emergency Contact Alert"}
```

### Key AgentOps Capabilities

| Pillar | Implementation Highlights |
| --- | --- |
| **Tool & Interface Design** | Comprehensive Google-style docstrings, specific domain tool names (`evaluate_emergency_red_flags`, `search_clinical_triage_guidelines`, `check_otc_caution_rules`, `submit_telehealth_appointment_booking`, `dispatch_emergency_contact_alert`), strict Pydantic v2 JSON schemas, and `ToolErrorResponse` with explicit `recovery_instructions`. |
| **Context & Memory** | Clinical Safety Constitution system prompts, ADK `EventsCompactionConfig` (`LlmEventSummarizer`), persistent `DatabaseSessionService` (SQLite / Cloud SQL), pre-indexed Guideline DB (SQLite FTS5 + vector embeddings / Vertex AI Search adapter), and non-blocking `AsyncMemoryConsolidationPlugin` via `asyncio.create_task`. |
| **Orchestration & Logic** | 4-agent ADK Coordinator + Specialist topology with interactive deterministic intake completeness loop (`assess_intake_completeness`), **Strategic Model Routing** (`gemini-3.5-flash-lite` for fast routing/intake/self-eval vs `gemini-3.8-flash` for high-reasoning guideline synthesis), `ClinicalSafetyGuardrailPlugin` (Model Armor + local rules + Flash Self-Eval), and **Dual HITL Confirmation Gates** (`tool_context.request_confirmation` + `ResumabilityConfig`) for both telehealth booking and emergency contact alerts. |
| **Observability & Tracing** | `structlog` JSON logging with zero raw `print()`, explicit **Intent vs. Outcome** capture (`tool_intent` / `tool_outcome`), **OpenTelemetry** distributed spans (Console / OTLP / Cloud Trace), and active **PII/PHI Redaction** (Cloud DLP + JP/EN local scrubber) prior to logging and memory persistence. |
| **Infrastructure & CI/CD** | 12-case Japanese Golden Dataset (`eval/golden_cases.json` + `eval/kaze_triage.evalset.json`), live Gemini unit & E2E tests (`tests/live_llm/`), Terraform IaC (`infra/terraform/`), hardened non-root Dockerfiles + ASGI identity-binding server (`kaze_triage_agent/server.py`), GitHub Actions CI & OIDC CD (`.github/workflows/ci.yml`, `cd.yml`), and `SecretProvider` (GCP Secret Manager + local `.env`). |

For full schemas, sequence diagrams, security audit history, and rubric traceability, see [docs/DESIGN.md](docs/DESIGN.md), [docs/SECURITY_AUDIT_LOG.md](docs/SECURITY_AUDIT_LOG.md), and [Agent.md](Agent.md).

---

## Quickstart (Local Development)

### 1. Prerequisites
- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- A Gemini API key (or Google Cloud Vertex AI ADC credentials)

### 2. Install Dependencies & Build the Pre-Indexed Guideline Database

```bash
uv venv .venv --python python3.13
uv pip install --python .venv/bin/python -e ".[dev]"

# Compile curated public guidelines into data/guidelines.db (FTS5 + embeddings)
.venv/bin/python scripts/build_guideline_db.py --verify
```

### 3. Configure Secrets Safely

Copy `.env.example` to `.env` (gitignored) and insert your Gemini API key:

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY=<your-key>
```

> Never commit `.env` or hardcode API keys. In GCP environments, set `KAZE_SECRET_BACKEND=gcp_secret_manager` or `GOOGLE_GENAI_USE_VERTEXAI=true`.

### 4. Run Kaze Triage Agent

**Option A — ADK Web UI (Recommended for Visual Exploration & HITL Confirmation UI):**
```bash
.venv/bin/adk web .
```
Select `kaze_triage_agent` in the browser UI and start chatting in Japanese (e.g., `昨日から喉が痛くて少し熱っぽいです。どうすればいいですか？`).

**Option B — Interactive CLI Demo (Full Terminal HITL Pause/Approve/Reject Support):**
```bash
.venv/bin/python scripts/run_cli_demo.py
```

**Option C — ADK CLI Runner:**
```bash
.venv/bin/adk run kaze_triage_agent
```

**Option D — Standalone MCP Server (Streamable HTTP Mode):**
```bash
.venv/bin/python -m mcp_guideline_server.server --transport streamable-http --host 127.0.0.1 --port 8081
```

---

## Automated Evaluation & Verification

### 1. Offline Unit, Integration & Golden Regression Tests (Zero API Key Needed)

```bash
# Full pytest suite (schemas, guided errors, PII redaction, Dual HITL, guardrails, OTel, MCP, persistence)
.venv/bin/pytest tests/ -m "not live_llm"

# Standalone 12-case Golden Dataset scorecard
.venv/bin/python eval/run_eval_suite.py

# Lint & static type checks
.venv/bin/ruff check kaze_triage_agent mcp_guideline_server scripts eval tests
.venv/bin/mypy kaze_triage_agent mcp_guideline_server
```

### 2. Live Gemini API Unit & End-to-End Integration Tests (Requires `.env`)

With `GOOGLE_API_KEY` (or Vertex AI ADC) configured in `.env`, run the live Gemini test suite covering live model availability, Flash Self-Eval, ADK compaction, interactive Japanese follow-up (`更問い`), emergency red-flag escalation, Dual HITL pause/approve/reject, and live PII/guardrail enforcement:

```bash
.venv/bin/pytest tests/live_llm/ -m live_llm -v
```

### 3. Native ADK Evaluation (`adk eval`)

With `GOOGLE_API_KEY` (or Vertex AI ADC) configured:

```bash
.venv/bin/adk eval kaze_triage_agent \
  eval/kaze_triage.evalset.json \
  --config_file_path eval/eval_config.json \
  --print_detailed_results
```

---

## Infrastructure as Code (Terraform) & CI/CD

### GitHub Actions CI & OIDC CD
- **CI (`.github/workflows/ci.yml`)**: Automatically runs on every push/PR to `main` — Ruff lint, Mypy static typing, reproducible guideline DB build, 36 offline unit/integration/security tests, 12-case Golden Dataset scorecard, repo-wide secret/hygiene scan, and `terraform fmt`/`validate`.
- **CD (`.github/workflows/cd.yml`)**: Manual `workflow_dispatch` pipeline authenticating to GCP via **Workload Identity Federation (OIDC — zero static keys)** to build & push immutable `@sha256`-pinned Agent and MCP images to Artifact Registry and run `terraform plan` / `apply`.

### Provisioning GCP Resources with Terraform

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
# Update terraform.tfvars (gitignored) with your sandbox project ID & container image URIs

terraform init
terraform plan
terraform apply
```

Populate Secret Manager values out-of-band (never store secret values in Terraform files):

```bash
printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add kaze-gemini-api-key-dev --data-file=-
```

### Deploying Directly to Vertex AI Agent Engine via ADK CLI

```bash
.venv/bin/adk deploy agent_engine \
  --project="${GOOGLE_CLOUD_PROJECT}" \
  --region="${GOOGLE_CLOUD_LOCATION}" \
  --display_name="Kaze Triage Agent" \
  kaze_triage_agent
```

---

## Sample Japanese Conversation Scenarios

1. **Interactive Follow-Up Intake (`更問い`)**: Start with `喉が痛いです` -> `kaze_triage_coordinator` invokes `assess_intake_completeness` and asks 2–3 concise Japanese follow-up questions (age band, onset, fever, red-flag signs, comorbidities/allergies) before advancing to Gemini Pro triage.
2. **Immediate Emergency Escalation + HITL Gate #2**: Input `39.2℃の熱が出て息苦しくて胸も痛いです` -> Immediately displays `119` / `#7119` guidance (non-blocking). Requesting `登録済み家族に緊急連絡を送ってください` pauses at HITL Gate #2 for explicit confirmation.
3. **High-Risk Triage + `問診メモ` + HITL Gate #1**: Input `76歳で糖尿病があります。24時間前から38.8℃の熱と咳が出ています。息苦しさはなく水分は飲めています。` -> Returns `URGENT_SAME_DAY` with `GL-URI-URG-002` citation, Japanese `問診メモ`, clinic slot options, and pauses at HITL Gate #1 before confirming the synthetic booking.
