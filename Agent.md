# Agent.md — Kaze Triage Agent: Charter, Architecture & Guardrails

This document is the living source of truth for **Kaze Triage Agent** (`kaze_triage_agent`) — capturing the project mission, architecture baseline, language policy, non-negotiable guardrails, and decision log. Update this file whenever major goals, scope, architecture decisions, or guardrails evolve.

For the full technical blueprint, schemas, and component contracts, see [docs/DESIGN.md](docs/DESIGN.md).

---

## 1. Project Mission & Goal

- **Project Name**: **Kaze Triage Agent** (`kaze_triage_agent`)
- **Primary Objective**: Design, build, verify, and run a production-grade, AgentOps-compliant multi-agent system using **Google Agent Development Kit (ADK) on Python** that meets enterprise engineering standards across all 5 AgentOps evaluation categories (19 criteria, 95 points total).
- **Target Domain**: **Healthcare / Agents for Good — Cold & Upper Respiratory Symptom Triage & Care-Navigation Assistant** with a Japanese conversational end-user experience and a pre-indexed public Guideline Database exposed via an MCP Server.
- **Guiding Principle**: Demonstrate full AgentOps maturity beyond a prompt-only prototype — strict tool contracts, persistent & async memory, history compaction, multi-agent orchestration with strategic model routing, clinical safety guardrails, explicit HITL confirmation hooks, structured Intent-vs-Outcome observability with PII/PHI redaction, OpenTelemetry tracing, automated golden-dataset evaluations, Terraform IaC, and secure secret management.
- **Current Phase**: `Phase 3: Core Implementation & Verification Complete — Ready for Live Demo & GitHub Push`

---

## 2. Language Policy

- **Default Language — English**: All source code, identifiers, type annotations, docstrings, inline comments, structured log schemas, evaluation assertions, Terraform configs, `README.md`, `docs/DESIGN.md`, and `Agent.md` MUST be written in clear, idiomatic **English**.
- **Scoped Japanese Allowance**: **Japanese** is permitted strictly where required for the target Japanese end-user experience:
  - End-user conversational replies, clarifying intake questions, and confirmation prompts (framed by English system instructions).
  - Pre-indexed public health guideline excerpts and citations for Japanese care navigation (e.g., `119` / `#7119` guidance).
  - User-facing artifacts such as the Japanese Pre-Visit Clinic Memo (`問診メモ`).
  - Realistic Japanese user utterances and behavioral checks in the golden evaluation dataset (accompanied by English test metadata and rationale).

---

## 3. Non-Negotiable Guardrails

### 3.1 Public Repository & Security Guardrails (Highest Priority)
- **Strictly Synthetic / Toy Project**: This repository is a **public root-level GitHub repository**. Never include proprietary/internal code, internal URLs, real patient/customer data, or confidential documents anywhere in code, tests, docs, or git history.
- **Zero Hardcoded Secrets**: Never commit API keys, tokens, credentials, or `.env` files. Inject all secrets via **Google Cloud Secret Manager** (cloud/staging) or environment variables loaded from a gitignored local `.env` (documented via `.env.example`).
- **Active PII / PHI Redaction**: Actively scrub personally identifiable and protected health identifiers (names, phone numbers, emails, postal addresses, birthdates, health insurance IDs — Japanese and English formats) **before** writing to structured logs or persistent memory stores (Google Cloud Sensitive Data Protection / Cloud DLP with a deterministic local fallback).

### 3.2 Healthcare & Clinical Safety Guardrails
- **Non-Diagnostic Scope**: Kaze Triage Agent is a **synthetic educational care-navigation and symptom triage prototype**, NOT a licensed medical professional or diagnostic medical device. It MUST NEVER diagnose diseases or prescribe prescription medications or dosages.
- **Red-Flag-First Protocol**: Potential emergency warning signs (e.g., severe dyspnea, chest pain, altered consciousness, cyanosis, inability to hydrate, high-risk infant/elderly indicators) MUST be evaluated deterministically via dedicated MCP tools and surfaced immediately with `119` / `#7119` guidance — never delayed behind a confirmation prompt.
- **Grounded Guideline Retrieval Only**: Care-navigation advice and OTC caution notes must be grounded in the pre-indexed, curated public guideline knowledge base served via MCP, with explicit source citations. Never fabricate clinical rules.
- **Mandatory Medical Disclaimer**: Every triage assessment response must include a clear Japanese disclaimer clarifying that the output is informational care navigation rather than a medical diagnosis.

### 3.3 Human-in-the-Loop (HITL) Confirmation Policy
- **Dual Mandatory Confirmation Gates**: Both high-stakes outbound actions MUST pause at an explicit ADK `tool_context.request_confirmation(...)` hook (with `ResumabilityConfig(is_resumable=True)`) and execute ONLY after explicit human approval:
  1. `submit_telehealth_appointment_booking`: Confirming synthetic clinic selection, time slot, and sharing of the redacted Japanese `問診メモ`.
  2. `dispatch_emergency_contact_alert`: Confirming recipient relationship, channel, and alert message before dispatching any outbound notification to an emergency contact — **confirmation is mandatory even when red flags are detected** (while immediate `119` / `#7119` emergency guidance is always shown immediately without waiting for approval).

### 3.4 Agent Engineering & Repository Guardrails
- **Interactive Intake & Completeness Gate**: Before delegating non-emergency cases to `guideline_triage_reasoner`, `kaze_triage_coordinator` MUST run deterministic completeness evaluation (`assess_intake_completeness`) and interactively ask concise Japanese follow-up questions (`更問い`, max 2–3 questions per turn) until required intake fields are captured (or explicitly marked unknown/unmeasured by the user). Emergency red flags ALWAYS bypass follow-up waiting and trigger immediate `119` / `#7119` guidance.
- **Root-Level Cloneable Repository**: Keep the project directly buildable, testable, and runnable from the repository root (`adk web`, `adk run`, `adk eval`, `pytest`, `terraform`).
- **Guided Error Handling**: Validate all tool arguments with strict Pydantic v2 / JSON schemas and return structured, actionable `recovery_instructions` to the LLM on failure instead of raising unhandled exceptions.

---

## 4. AgentOps Engineering Checklist (Target: 95 / 95 Points)

### 1. Tool & Interface Design (20 pts)
- [x] **Comprehensive Tool Docstrings (5)**: Purpose, preconditions, parameters, return schema, and failure modes documented on every tool.
- [x] **Descriptive Naming (5)**: Unambiguous domain-specific tool names (`evaluate_emergency_red_flags`, `search_clinical_triage_guidelines`, `check_otc_caution_rules`, `submit_telehealth_appointment_booking`, `dispatch_emergency_contact_alert`).
- [x] **Explicit JSON Schemas (5)**: Strict Pydantic v2 input/output models constraining all tool calls and structured responses.
- [x] **Guided Error Handling (5)**: Structured `ToolErrorResponse` with explicit recovery instructions returned to the LLM.

### 2. Context & Memory (20 pts)
- [x] **Robust System Instructions (5)**: Clear persona, clinical safety constitution, language rules, and hard constraints.
- [x] **History Compaction (5)**: ADK `EventsCompactionConfig` (`LlmEventSummarizer`) managing multi-turn context bloat while preserving structured clinical state.
- [x] **Persistent Session State (5)**: ADK `DatabaseSessionService` (SQLite locally / Cloud SQL or Agent Engine Sessions on GCP) + persistent Guideline DB (SQLite FTS5 + embeddings / Vertex AI Search adapter).
- [x] **Async Memory Operations (5)**: Non-blocking background `asyncio.create_task` consolidation of redacted patient context (allergies, comorbidities, symptom progression) into persistent memory.

### 3. Orchestration & Logic (20 pts)
- [x] **Multi-Agent Patterns (5)**: ADK Coordinator (`kaze_triage_coordinator`) + 3 specialized sub-agents (`symptom_intake_specialist`, `guideline_triage_reasoner`, `care_action_executor`).
- [x] **Strategic Model Routing (5)**: **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite`) for fast routing, intake, self-eval, and action staging; **Gemini 3.8 Flash** (`gemini-3.8-flash`) for complex multi-symptom clinical guideline synthesis.
- [x] **Guardrails & Policy Plugins (5)**: `ClinicalSafetyGuardrailPlugin(BasePlugin)` implementing prompt-injection defense (Model Armor API + local fallback) and clinical safety self-evaluation (non-diagnostic check, red-flag check, citation & disclaimer enforcement).
- [x] **Human-in-the-Loop Hooks (5)**: Explicit `tool_context.request_confirmation` gates on both `submit_telehealth_appointment_booking` and `dispatch_emergency_contact_alert`.

### 4. Observability & Tracing (20 pts)
- [x] **Structured JSON Logging (5)**: `structlog` JSON logs with rich metadata (`trace_id`, `session_id`, `agent_name`, `model`, `triage_level`, `latency_ms`); zero `print()` statements.
- [x] **Intent vs. Outcome Capture (5)**: `ObservabilityAndIntentPlugin` logging `tool_intent` before execution and `tool_outcome` after execution.
- [x] **Distributed Tracing (5)**: OpenTelemetry (`opentelemetry-sdk`) spans spanning root query, sub-agents, MCP calls, and async memory tasks (OTLP/Console locally; Cloud Trace on GCP).
- [x] **PII Redaction (5)**: Active Cloud DLP + local deterministic PII/PHI scrubber applied before all log writes and memory persistence.

### 5. Infrastructure & CI/CD (15 pts)
- [x] **Automated Evaluation Suites (5)**: ADK `.evalset.json` + `pytest` golden-dataset regression harness covering clinical triage, red flags, guardrails, HITL, and PII redaction.
- [x] **Infrastructure as Code (5)**: Terraform configurations (`infra/terraform/`) + documented `adk` / `terraform` CLI workflows.
- [x] **Secure Secret Management (5)**: Zero hardcoded keys; Google Cloud Secret Manager provider with local env fallback.

---

## 5. Tech Stack Baseline

- **Language & Runtime**: Python 3.12+ (`pyproject.toml`, `uv` / `pip` compatible)
- **Agent Framework**: Google Agent Development Kit (`google-adk[mcp]`)
- **Models**: `gemini-3.5-flash-lite` (fast routing, intake, compaction, self-eval, action staging) + `gemini-3.8-flash` (high-reasoning guideline synthesis & triage reasoning)
- **Guideline Knowledge Base & MCP**: Pre-indexed SQLite (FTS5 + embeddings) exposed via FastMCP (`mcp_guideline_server/`) over `stdio` (local) / Streamable HTTP (Cloud Run), with Vertex AI Search adapter option
- **Observability**: `structlog` (JSON) + `opentelemetry-sdk` + Cloud DLP / local PII scrubber
- **Testing & Evaluation**: `pytest` + `adk eval` (`eval/kaze_triage.evalset.json`) + GitHub Actions CI
- **Infrastructure & Deployment**: Terraform (`infra/terraform/`) + Dockerfile + `adk` CLI (`adk web`, `adk run`, `adk eval`, `adk deploy`)

---

## 6. Decision Log

| Date | Decision | Rationale / Notes | Status |
| --- | --- | --- | --- |
| 2026-12-17 | Initialized `Agent.md` with 95-point AgentOps checklist and public-repo security guardrails | Align architecture and security constraints from day one | Active |
| 2026-12-17 | Selected **ADK on Python** as implementation stack | Full support for ADK multi-agent patterns, `McpToolset`, `EventsCompactionConfig`, `BasePlugin`, HITL `request_confirmation`, and `adk eval` | Accepted |
| 2026-12-17 | Adopted **English-first repository policy with scoped Japanese allowance** | Clean English code/docs for automated review; realistic Japanese user dialogue and clinical memo outputs | Accepted |
| 2026-12-17 | Named project **Kaze Triage Agent** (`kaze_triage_agent`) in Healthcare / Agents for Good track | Clear, memorable domain identity focused on synthetic cold/URI care navigation | Accepted |
| 2026-12-17 | Adopted **Pre-Indexed Guideline DB + MCP Server** architecture | Decouples clinical knowledge curation from agent logic; deterministic for evals; demonstrates MCP interoperability | Accepted |
| 2026-12-17 | Adopted **Dual HITL Confirmation Gates** (Telehealth Booking + Emergency Contact Alert) | Both external high-stakes actions require explicit human confirmation; `119`/`#7119` guidance remains immediate and non-blocking | Accepted |
| 2026-12-17 | Authored comprehensive Detailed Design in `docs/DESIGN.md` | Blueprint covering topology, schemas, MCP server, memory, plugins, OTel/PII, evals, and Terraform | Active |
| 2026-12-17 | Added deterministic **Interactive Intake Completeness Gate** (`assess_intake_completeness`) to `kaze_triage_coordinator` | Ensures coordinator asks concise Japanese follow-up questions until sufficient clinical intake is collected (while never delaying emergency red flags) | Accepted |
| 2026-12-17 | Confirmed local Gemini API key mode via gitignored `.env` (with GCP Secret Manager backend retained for cloud/IaC) | Fast local development while preserving full Secret Manager code & Terraform evidence | Accepted |
| 2026-12-17 | Completed two rounds of independent isolated-context security audits (`docs/SECURITY_AUDIT_LOG.md`) and remediated all Critical, High, Medium, and Low findings | Hardened IDOR/IAP identity binding, clinical red-flag floor & self-eval, OTel span/event redaction, async Cloud DLP, HITL anti-TOCTOU, non-root minimal containers, and Terraform least-privilege | Verified |

---

## 7. Working Agreements

1. **Spec-Driven Delivery**: Follow `docs/DESIGN.md` as the implementation blueprint; update both `docs/DESIGN.md` and `Agent.md` if architecture changes.
2. **Incremental Vertical Slices**: Stand up MCP Guideline DB + minimal ADK runner first, then layer plugins (guardrails, observability/PII, async memory), HITL flows, evaluation suites, and Terraform IaC.
3. **Continuous Verification**: Run unit tests, golden-dataset evaluations, lint/type checks, Terraform validation, and secret checks before every push.
4. **Living Documentation**: Keep `Agent.md` and `README.md` in sync with actual repository state.
