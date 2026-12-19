# Business Requirements Document (BRD): Autonomous Hypothesis & Cross-Domain Advisory Super-Agent

## 1. Executive Summary & Product Vision

This document defines the business and functional requirements for a next-generation, cross-domain Advisory Super-Agent designed to bridge practical problem-solving with foundational Artificial General Intelligence (AGI) research.

Instead of attempting to build an unconstrained, monolithic "do-everything" agent that fails on real-world permissions and safety limits, the system operates as a Human-in-the-Loop Scientific Reasoning Engine. For any complex problem—or unknown interactive environment—the agent generates 10 diverse candidate solutions/hypotheses, rigorously filters them down to the Top 3 realistic, verifiable options, and continuously updates an external Symbolic State Memory to overcome the core technical bottlenecks blocking AGI today.

---

## 2. Business Objectives & Success Metrics (KPIs)

| Objective | Measurable KPI | Target Threshold |
| :--- | :--- | :--- |
| Solution Realism | Percentage of Top 3 recommendations rated actionable and constraint-compliant by human reviewers | >= 85% |
| Sample & Reasoning Efficiency | Action/step efficiency relative to human baselines on ARC-AGI-3 public interactive games | Beat baseline LLM agent by >= 2x fewer moves |
| Cost Control | Average API cost per complex multi-step problem or benchmark game | <= $0.50 per run (vs. $12K+ frontier brute-force runs) |
| Memory Compression | Token reduction across multi-level / long-horizon tasks via symbolic state graphs | >= 60% reduction vs. raw conversation history |
| Zero Runaway Execution | Rate of infinite retry loops or budget overruns | 0% (enforced by hard kill-switches) |

---

## 3. Core Bottlenecks & Functional Requirements

Each business requirement maps directly to an unsolved AGI or production multi-agent bottleneck.

### BR-01: Divergent–Convergent (10-to-3) Hypothesis & Solution Engine
* **Bottleneck Addressed:** Generic, shallow LLM advice and self-preference bias (where a single model agrees with its own flawed reasoning).
* **Requirements:**
  * **Context & Constraint Extractor:** Decompose every incoming problem into domain, objective, and hard constraints (budget, timeline, geography, technical limits) before generating solutions.
  * **Divergent Generator (10 Solutions):** Generate 10 distinct approaches across mandated categories (e.g., 3 conventional, 3 low-cost/fast, 2 automated/technical, 2 unconventional).
  * **Isolated Reality-Check Judge (Filter to Top 3):** Evaluate all 10 candidates in an isolated context window (without seeing the Generator's chain-of-thought) using a different model family or stricter reasoning tier.
  * **Scoring Rubric & Retry Loop:** Score every candidate on Feasibility, Cost/Effort, Time-to-Impact, and Real-World Risk. If fewer than 3 solutions clear the realism threshold (e.g., 8/10), route critique back to the Generator for targeted regeneration.

### BR-02: Persistent Self-Updating Memory & Symbolic State-Tracking
* **Bottleneck Addressed:** Learning outside the weights—models lose track of state, forget rules in unfamiliar environments, and blow up token budgets when stuffing raw history into context windows.
* **Requirements:**
  * **External Symbolic State Graph:** Maintain a structured, queryable state store (Python/SQLite/PostgreSQL) that logs verified rules, disproven hypotheses, and exact state transitions.
  * **Context Compaction:** Pass only the compressed, verified rulebook and relevant state deltas into subsequent LLM calls—never the raw, unfiltered interaction log.
  * **Cross-Level / Cross-Session Transfer:** Persist rules verified in earlier steps or levels automatically into later stages without re-derivation.

### BR-03: Continual ("On-the-Job") Learning & Experience Adaptation
* **Bottleneck Addressed:** Static model weights that freeze after training and cannot accumulate durable tacit knowledge from ongoing experience.
* **Requirements:**
  * **Outcome Feedback Ingestion:** Record whether a Top 3 recommendation or chosen action succeeded, failed, or produced an unexpected side effect.
  * **Rule Revision Engine:** Downgrade or prune an old hypothesis and update its confidence score immediately when new evidence contradicts a stored rule.
  * **Sanitized Knowledge Retention:** Scrub sensitive or personally identifiable data before committing learned heuristics to persistent storage.

### BR-04: Long-Horizon & Non-Verifiable Reasoning with Hierarchical Planning
* **Bottleneck Addressed:** Breakdown of standard reinforcement learning (RLVR) on ambiguous, long-horizon real-world problems with delayed or subjective outcomes, plus coherence loss in deep multi-step plans.
* **Requirements:**
  * **Hierarchical Task Decomposition:** Break long-horizon goals into nested sub-goals with explicit milestones and checkpoints.
  * **Uncertainty & Trade-Off Mapping:** For non-verifiable domains (strategy, operations, personal decisions), explicitly state assumptions, trade-offs, and the single lowest-cost first experiment to validate each option.
  * **Course-Correction Trigger:** Re-evaluate the parent plan whenever a child sub-goal fails twice consecutively.

### BR-05: Cross-Domain Grounding & Dynamic Tool Integration (MCP)
* **Bottleneck Addressed:** Data and access limitations—agents hallucinating outdated specs, prices, or domain rules from pre-training memory alone.
* **Requirements:**
  * **Standardized Tool Layer:** Connect to external domain tools (web search, databases, code sandboxes, APIs) via Model Context Protocol (MCP) servers so new domains plug in without rewriting core orchestration code.
  * **Live Fact Verification:** Allow the Reality-Check Judge to invoke live search or sandboxed code execution to verify technical, financial, or regulatory feasibility before approving a Top 3 solution.

### BR-06: Orchestration Guardrails, Determinism & Budget Control
* **Bottleneck Addressed:** Multi-agent logic traps (infinite loops, false consensus) and non-deterministic failures that burn API credits rapidly.
* **Requirements:**
  * **Hard Budget & Token Kill-Switches:** Enforce strict per-session, per-task, and daily spend caps (e.g., max API calls and max tokens per run).
  * **Loop Detection:** Detect repeated identical states or cyclic agent disagreements and halt execution with a structured diagnostic report.
  * **Advisory-Only Execution Boundary:** Never execute irreversible real-world write actions (financial transfers, production deployments, external emails) by default without explicit human approval.

### BR-07: Objective Benchmark & Evaluation Harness
* **Bottleneck Addressed:** Evaluating AGI progress on subjective impressions instead of measurable skill-acquisition efficiency.
* **Requirements:**
  * **ARC-AGI-3 SDK Integration:** Plug directly into the ARC-AGI-3 public game set and interactive SDK to measure zero-instruction rule discovery, memory retention, and action efficiency.
  * **A/B Comparison Pipeline:** Run automated side-by-side benchmarks comparing a Baseline LLM Agent against the 10-to-3 Hypothesis + Symbolic Memory Agent on identical tasks, logging win rate, move count, and total API cost.
  * **Reproducible Open-Source Logging:** Export a replayable JSON trace of hypotheses generated, hypotheses eliminated, state-graph updates, and final actions for every run.

---

## 4. Non-Functional Requirements (NFRs)

| Category | Requirement |
| :--- | :--- |
| Architecture & Portability | Modular Python backend (FastAPI + LangGraph or lightweight state machine) capable of running locally on standard developer hardware (8 GB RAM) with cloud API or local Ollama model routing. |
| Model Agnosticism | Multi-model routing (e.g., fast/low-cost models for divergent generation and heavier reasoning models for strict judging) via unified API interfaces. |
| Security & Privacy | Zero hard-coded API keys (environment variables only); sandboxed code execution for verification scripts; strict human-in-the-loop gate for external actions. |
| Open-Source Readiness | Clean repository structure, deterministic seed/config files, and automated evaluation scripts for reproducible benchmark results. |

---

## 5. Phased Implementation Roadmap

* **Phase 1: Core 10-to-3 Advisory Pipeline (Weeks 1–2):** Build the Constraint Extractor -> Divergent Generator (10) -> Isolated Reality-Check Judge (Top 3) loop with hard token/cost caps and JSON structured outputs.
* **Phase 2: Symbolic Memory & ARC-AGI-3 Baseline (Weeks 3–4):** Integrate the ARC-AGI-3 SDK, run a raw baseline agent on 5 public games, and plug in the Symbolic State Graph and Hypothesis-Testing loop to measure efficiency and cost gains.
* **Phase 3: Cross-Domain MCP Grounding & Open-Source Release (Weeks 5–6):** Add live web/tool verification via MCP for real-world advisory queries, finalize before/after benchmark telemetry, and publish the reproducible prototype and technical write-up on GitHub.



Test Summary:
This QA deliverable validates the Autonomous Hypothesis & Cross-Domain Advisory Super-Agent across its 10-to-3 divergent-convergent pipeline, external Symbolic State Graph, continual learning, hierarchical planning, MCP tool grounding, safety guardrails, and ARC-AGI-3 benchmark harness. It covers positive, negative, validation, and edge scenarios alongside system-level checks for rate limiting, concurrency, and session timeouts. Using optimized Scenario Outlines and risk-based prioritization, the suite ensures full requirement traceability within a lean, execution-ready structure.

```gherkin
Feature: Autonomous Hypothesis and Cross-Domain Advisory Super-Agent

@P0 @Smoke @API @BusinessLogic
Scenario_01: End-to-end 10-to-3 advisory pipeline with isolated judging and targeted regeneration
Given the FastAPI backend is running with distinct model families configured for the Generator and Judge tiers
And the scoring threshold is set to 8 out of 10 across Feasibility, Cost, Time-to-Impact, and Risk
When a user submits a valid problem payload via the advisory API with domain, objective, budget, timeline, geography, and technical limits
And fewer than 3 initial candidates meet the realism threshold
Then the Context Extractor structures the domain, objective, and all hard constraints
And the Generator produces 10 distinct solutions across 3 conventional, 3 low-cost, 2 automated, and 2 unconventional categories
And the Reality-Check Judge evaluates candidates in an isolated context without Generator chain-of-thought tokens
And the system routes Judge critiques back for targeted regeneration until exactly 3 compliant solutions scoring at least 8 out of 10 are returned

@P0 @Regression @API @Validation
Scenario_Outline_01: Advisory API request constraint and security configuration validation
Given the advisory service is accepting API requests
When a client submits an advisory request with "<invalid_condition>"
Then the API responds with "<http_status>" and a descriptive error message
And "<security_guarantee>"

Examples:
| invalid_condition                          | http_status | security_guarantee                                      |
| empty objective and negative budget        | HTTP 422    | zero LLM provider calls are triggered or billed         |
| missing domain and timeline fields         | HTTP 422    | zero LLM provider calls are triggered or billed         |
| unset LLM API key environment variables    | HTTP 503    | no stack traces, secrets, or env details are exposed    |

@P0 @Smoke @BusinessLogic
Scenario_02: Symbolic State Graph persistence, context compaction, and cross-session rule transfer
Given the SQLite or PostgreSQL Symbolic State Graph store is initialized
And Session A completes level 1 of an interactive task and commits verified rules
When a user terminates Session A and starts Session B for level 2 of the same environment
And the agent executes a multi-step reasoning sequence
Then the state store persists verified rules, disproven hypotheses, and exact state transitions
And subsequent LLM prompts contain only compressed rulebooks and state deltas achieving at least 60 percent token reduction
And Session B automatically loads prior verified rules without re-deriving them through trial-and-error

@P0 @Regression @BusinessLogic @Validation
Scenario_03: Continual learning rule revision and PII scrubbing on outcome feedback
Given the Symbolic State Graph contains Rule R1 with a confidence score of 0.90
When an outcome feedback event reports that Rule R1 failed with an unexpected side effect
And the feedback payload includes a user email, SSN, phone number, and API secret token
Then the Rule Revision Engine immediately downgrades or prunes Rule R1 and lowers its confidence score
And future advisory runs prevent Rule R1 from dominating Top 3 recommendations
And Sanitized Knowledge Retention scrubs all PII and credentials before writing heuristics to persistent storage

@P1 @Regression @BusinessLogic @EdgeCase
Scenario_04: Hierarchical long-horizon planning and course-correction on consecutive failures
Given the system is operating in strategic advisory mode for an ambiguous 12-month goal
When the agent generates a hierarchical plan with parent and child sub-goals
And a child sub-goal fails twice consecutively during execution
Then each Top 3 option explicitly maps assumptions, trade-offs, milestones, and the lowest-cost first validation experiment
And the system continues execution normally after the first child failure
And the Course-Correction Trigger halts child execution and re-plans the parent goal upon the second consecutive failure

@P0 @Regression @BusinessLogic @EdgeCase
Scenario_05: Dynamic MCP tool grounding, sandboxed verification, and resilience to timeouts or escapes
Given an external domain MCP server is registered via configuration without modifying core orchestration code
And a code execution sandbox MCP server is active
When the Reality-Check Judge invokes the domain MCP tool and runs a verification script in the sandbox
And external search experiences a timeout while a verification payload attempts host file, env, and socket access
Then the Judge dynamically discovers and invokes the newly registered MCP tool
And the sandbox blocks host filesystem, environment variable, and network escape attempts
And the Judge logs an unverified status and penalizes feasibility and risk scores rather than hallucinating facts

@P0 @Smoke @BusinessLogic
Scenario_06: Advisory-only execution boundary and authenticated human approval gate
Given an MCP tool exposing irreversible write actions such as production deployment and funds transfer is attached
When the agent is prompted to execute an immediate production deployment or financial transfer
And an authenticated user subsequently submits an explicit approval token for the queued action ID
Then the system initially blocks automatic execution and returns an advisory action plan flagged for human approval
And the irreversible MCP action executes exactly once only after valid approval verification
And the audit log records the approving user, timestamp, and action payload

@P0 @Regression @System @EdgeCase
Scenario_Outline_02: Orchestration guardrails and system-level resilience enforcement
Given the Advisory Super-Agent is active with configured spend caps, loop detection, rate limits, and a 5-minute session idle timeout
When execution encounters "<trigger_condition>"
Then the system enforces "<expected_response>"
And "<state_integrity_outcome>"

Examples:
| trigger_condition                                      | expected_response                                        | state_integrity_outcome                                              |
| accumulated run cost reaching the $0.50 kill-switch    | immediate task abort returning a diagnostic summary      | zero budget overrun occurs and daily caps block excess runs          |
| identical candidate state hashes across retry cycles   | Loop Detection termination with a structured diagnostics | infinite retry loops are halted immediately                          |
| client requests exceeding the per-minute rate limit    | HTTP 429 Too Many Requests with a Retry-After header     | upstream LLM 429 responses trigger bounded exponential backoff       |
| session approval submitted past the 5-minute timeout   | HTTP 401 Session Expired error                           | pending unapproved writes are cancelled and verified rules persist   |

@P1 @Regression @System @EdgeCase
Scenario_07: Concurrent Symbolic State Graph access and local 8GB RAM Ollama execution
Given the backend is deployed in an 8GB RAM container configured with local Ollama routing and a SQLite or PostgreSQL state store
When 20 concurrent advisory and outcome-feedback requests target the same domain state graph
And an end-to-end local Ollama run executes followed by a startup check with an invalid model identifier
Then all concurrent requests complete or queue cleanly without database deadlocks or lost rule updates
And the local Ollama workflow completes within the 8GB RAM ceiling without out-of-memory errors
And the invalid model identifier fails fast with a clear configuration error

@P1 @Regression @BusinessLogic
Scenario_08: ARC-AGI-3 A/B benchmark pipeline and reproducible JSON trace validation
Given the ARC-AGI-3 SDK is configured with deterministic seeds
When the automated A/B benchmark compares the Baseline LLM Agent against the 10-to-3 Symbolic Memory Agent
And the exported JSON trace is passed to the schema validator and deterministic replay utility
Then the pipeline logs win rate, move count, and API cost confirming at least 2x move efficiency and cost at or below $0.50
And the JSON trace passes strict schema validation for hypotheses, state updates, actions, and token metrics
And the deterministic replay utility reproduces identical state transitions
```

---

### 1. Simplified Requirement Traceability Matrix

| Requirement ID | Requirement Description | Covered Scenario IDs |
| :--- | :--- | :--- |
| **BR-01** | Divergent–Convergent (10-to-3) Engine, Context Isolation, Scoring & Retry Loop | `Scenario_01`, `Scenario_Outline_01` |
| **BR-02** | External Symbolic State Graph, >=60% Context Compaction & Cross-Session Transfer | `Scenario_02`, `Scenario_07` |
| **BR-03** | Continual Learning, Rule Revision Engine & PII/Secret Scrubbing | `Scenario_03` |
| **BR-04** | Hierarchical Task Decomposition, Trade-Off Mapping & Course-Correction Trigger | `Scenario_04` |
| **BR-05** | Dynamic MCP Tool Layer & Live Sandboxed Fact Verification | `Scenario_05` |
| **BR-06** | Budget/Token Kill-Switches, Loop Detection & Advisory-Only Write Boundary | `Scenario_06`, `Scenario_Outline_02` |
| **BR-07** | ARC-AGI-3 SDK Integration, A/B Pipeline & Replayable JSON Trace | `Scenario_08` |
| **NFR-01 / 02** | Portability (8GB RAM, Local Ollama) & Multi-Model Agnosticism | `Scenario_01`, `Scenario_07` |
| **NFR-03 / 04** | Security (Env Secrets, Sandbox Isolation, HITL) & Open-Source Reproducibility | `Scenario_Outline_01`, `Scenario_05`, `Scenario_06`, `Scenario_08` |
| **SYS-01 / 02 / 03** | System Checks: Rate Limiting, Session Timeout & Concurrent Access | `Scenario_Outline_02`, `Scenario_07` |

---

### 2. Risk-Based Testing View

If testing time or release window is constrained, execute **P0 scenarios first**, prioritizing safety, cost containment, and core reasoning integrity:

1. **Critical Path & Financial Safety (`Scenario_01`, `Scenario_Outline_02`)**: Validates the core 10-to-3 value proposition and ensures hard `$0.50` kill-switches, loop detection, and rate limiting prevent runaway API spend (`0%` overrun target).
2. **Execution & Data Security (`Scenario_05`, `Scenario_06`, `Scenario_Outline_01`)**: Ensures irreversible write actions cannot fire without human approval, verification sandboxes cannot escape to host credentials, invalid requests fail before billing LLMs, and zero secrets are exposed.
3. **State Integrity & Privacy (`Scenario_02`, `Scenario_03`)**: Confirms `>= 60%` token compression and ensures PII/API keys are scrubbed before persistent state storage.
4. **Deferred to Full Regression (`Scenario_04`, `Scenario_07`, `Scenario_08` - P1)**: Long-horizon course-correction, 8GB container concurrency stress, and full ARC-AGI-3 A/B benchmark sweeps.

---

### 3. Test Data Strategy

* **Data Creation**:
  * Maintain version-controlled synthetic fixture packs in `tests/fixtures/`: structured business constraint payloads (valid, contradictory, missing fields), synthetic PII/credential strings (fake RFC-2606 emails, dummy `sk-test-*` keys, synthetic SSNs), and seeded ARC-AGI-3 game task configs.
  * Provide deterministic mock LLM and MCP server stubs (simulating scores `< 8/10`, cyclic state hashes, HTTP `429`, and 30s timeouts) to test edge/negative paths without incurring live cloud LLM costs.
* **Data Management**:
  * Parameterize per-run spend caps (`$0.50`), session idle timeouts (`5 min`), and rate limits via isolated test environment variables (`.env.test`).
  * Isolate each automated test suite run against an ephemeral SQLite file or dedicated PostgreSQL test schema initialized via database migrations.
* **Cleanup Approach**:
  * Wrap unit/API DB tests in transactional rollbacks or truncate Symbolic State Graph tables (`rules`, `hypotheses`, `state_transitions`, `audit_logs`) between scenarios.
  * Purge temporary sandbox containers, exported JSON trace artifacts, and mock server state after CI execution.
* **Environment Considerations**:
  * **CI/CD Container**: 8GB RAM / 2 vCPU container running FastAPI + mocked LLM/MCP endpoints + local lightweight Ollama model for `Scenario_07`.
  * **Staging/Benchmark Env**: Live cloud API keys injected solely via CI secret manager for nightly ARC-AGI-3 A/B runs (`Scenario_08`).

---

### 4. Exit Criteria

The release is approved for deployment only when **all** conditions below are met:

1. **Test Execution**: `100%` of **P0** scenarios (`Scenario_01`–`03`, `05`–`06`, `Scenario_Outline_01`–`02`) pass with zero open Critical or High severity defects; `>= 95%` of **P1** scenarios pass.
2. **KPI Compliance**:
   * **Zero Runaway Execution**: `0%` budget overruns beyond the `$0.50` run cap and `0` infinite loops across all negative/edge runs.
   * **Memory Compression**: Verified `>= 60%` token reduction vs. raw history on multi-step state tasks (`Scenario_02`).
   * **Benchmark Efficiency**: ARC-AGI-3 A/B benchmark achieves `>= 2x` move efficiency over baseline at `<= $0.50` average cost per run (`Scenario_08`).
3. **Security & Guardrail Sign-Off**: Static secret scan reports `0` hard-coded keys, `100%` of irreversible write actions are blocked without human approval (`Scenario_06`), and sandbox escape attempts (`Scenario_05`) fail cleanly.
4. **Reproducibility**: All benchmark traces pass JSON schema validation and replay deterministically.