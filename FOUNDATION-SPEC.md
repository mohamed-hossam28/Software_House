# Software House — Orchestrator foundation

**Design for review. Implementation requires separate approval.** This specification covers the Software House builder. Each generated application has its own versioned Project Specification.

## Problem Statement

A person asking for a task manager should be able to add a task, mark it complete and see that change after refreshing. A generator can deliver working API routes while omitting the checkbox, or show a success message without saving the change. The user has no reliable way to tell which parts work and should never have to diagnose a failed import or repair a database migration.

The existing fixed pipeline makes changes expensive. A missed requirement can propagate into planning and testing. Work can start before dependencies are ready, and a repair can invalidate evidence gathered on an earlier build.

## Solution

A nontechnical user describes a web app, reviews a short story and scope together, and receives source code, local Docker instructions and a working app only after the current build passes verification. The user can change the request during or after the build. The previous working version remains available while changes are checked.

LangGraph runs an Orchestrator that dispatches specialists and reviews every return. Python handles known routes, permissions, budgets and acceptance. A model handles interpretation and judgment. A separate Test agent defines expected behavior from approved requirements. Integration checks the assembled source. Runtime checks the running app.

**Foundation boundary.** Build progress, agent context and review checkpoints live in memory for the current process. A pause can resume while that process is alive. Closing the process loses that progress. Delivered files and the generated application's SQLite data are separate from builder state.

## User Stories

### Define the app

1. As a user, I want to describe an idea in everyday language so that I can start without a technical specification.
2. As a user with a broad idea, I want a small suggested feature set so that I can decide what belongs in the first version.
3. As a user with clear requirements, I want to skip unnecessary questions so that I can review the proposal immediately.
4. As a user, I want related questions together with recommendations, alternatives and space for my own answers so that I can clarify scope quickly.
5. As a user, I want conflicts, unsupported requests, assumptions and exclusions explained so that I know exactly what I am approving.
6. As a user, I want to review the requirements and a representative journey together so that I can change either before work begins.
7. As a user, I want suggestions from research kept provisional so that unfamiliar terminology cannot expand my project without consent.

### Follow and revise the build

8. As a user, I want progress based on actual work so that I can distinguish submitted changes from verified results.
9. As a user, I want to add a forgotten requirement mid-build so that unrelated work can continue.
10. As a user, I want changed scope highlighted for approval so that earlier decisions remain intact.
11. As a user, I want a warning before any data loss so that I can decline a destructive change.
12. As a user, I want to cancel a run safely so that a partial build cannot replace my working app.
13. As a user, I want to resume a pending review while Software House is running so that I do not have to repeat my answers.
14. As a user, I want a clear warning about losing unfinished progress on shutdown so that I understand the foundation's limits.

### Use the result

15. As a user, I want every agreed page and navigation path so that I can complete a whole journey.
16. As a user, I want usable keyboard controls and responsive layouts so that I can use my preferred browser and device.
17. As a user, I want actionable errors and safe retries so that a failed submission does not create duplicates.
18. As a user, I want saved changes to survive a refresh so that I can trust what the application displays.
19. As a user, I want my last verified app to stay available during revisions so that a failed change does not interrupt my work.
20. As a user, I want local source and accurate Docker instructions so that I can run the app independently.
21. As a user, I want a plain-language explanation when verification cannot finish so that I understand what is still unavailable.

### Maintain and evaluate the builder

22. As a maintainer, I want each specialist to receive a focused assignment so that I can evaluate it in isolation.
23. As a maintainer, I want traceable requirements, interactions, tickets and evidence so that I can identify missing behavior.
24. As a maintainer, I want staged changes and exclusive file ownership so that parallel work cannot overwrite valid results.
25. As a maintainer, I want decisions, resource usage and failed attempts recorded so that I can diagnose loops and control cost.
26. As a maintainer, I want reusable checks against deliberately broken apps so that I can detect false passes.
27. As a maintainer, I want a replaceable state store so that durable recovery can be designed separately.

## Implementation Decisions

### 1. Graph and authority

The graph starts at the Orchestrator. It alone dispatches each public node. Every invocation returns to it, including parallel results. Internal drafting and review steps remain private. The Orchestrator routes directly to END when a run terminates.

| Public node | Assignment | Return |
| --- | --- | --- |
| Requirements | Request, relevant scope and answers | Questions, reviewed requirements or blockers |
| UI/UX | Reviewed requirements and design feedback | Story, page inventory, design system and interactions |
| Architecture | Approved scope, UI/UX and existing contracts | Reviewed feature designs and shared contracts |
| Planner | Validated Project Specification and current ownership | Versioned tickets, dependencies and deliverables |
| Database | Entity and query contracts | Models, queries, migrations and evidence |
| Backend | API, query and business contracts | Routes, services, exports and evidence |
| Frontend | Pages, interaction mappings and APIs | Connected pages and browser evidence |
| Testing | Approved behavior, journeys and contracts | Protected scenarios, coverage and gaps |
| Integration | Generated source, plan, tickets and manifests | Structural findings and affected owners |
| Runtime | Current build and validated suite | Consolidated live results and evidence |

Use one configurable decision model and separate prompts for review, feedback, impact, diagnosis and recovery. Python selects known next actions. Validate model proposals against a closed action set covering dispatch, clarification, approval, result acceptance, revision, local repair, replanning, architecture changes, verification, pause and completion. A model cannot authorize its own access, waive a failed check or override the completion gate.

Register each specialist's capabilities, public entry point and Pydantic schemas. Each invocation identifies the project, revision, assignment, specialist, permissions, dependencies, scoped references and remaining budget. Each result identifies its invocation, status, deliverables, evidence, problems, token use and suggested next action. Keep specialist prompts, validators, evaluation data and tools with their owner.

### 2. In-process state and human decisions

Use serializable Project state behind a replaceable in-memory store. Track stable IDs, relevant versions, approvals, contracts, ticket status, ownership, usage, verification and decision history. A Code Manifest contains File Manifests with purpose, owner, imports, exports, version and written status. Keep large artifacts outside model context and refer to them by revision. Keep test workspaces separate from delivered files.

Save an in-memory Build checkpoint after each task review. Pause through LangGraph interrupts and bind responses to the current run, revision and pending question or approval. Resume the matching specialist once. Reject stale submissions and avoid replaying side effects. Preserve one active local build at a time with concurrent work inside it. Cancellation releases resources at a safe point.

The Orchestrator owns user communication. Use everyday language for product choices. Show progress from real milestones and ticket states. During generation offer feedback without a live preview. Scope changes reopen affected decisions and highlight the differences. In-scope, data-preserving adjustments may proceed automatically. Obtain explicit consent for changes to approved requirements, new features and potential data loss.

### 3. From request to Project Specification

- **Requirements.** Extract functional and non-functional needs, intended users, stable IDs, observable acceptance criteria, assumptions and exclusions. Resolve contradictions, describe failures and alternatives, and suggest overlooked cases without silently adding them. Ask at most three batches of ten product questions with individual answer fields. Skip unnecessary rounds. Keep answers in state. Present remaining defaults for explicit approval. Optional direct research permits two generic searches per interview with private details blocked and sources recorded.
- **Requirements Reviewer.** Check a near-final draft independently against the request and answers. Cite each discrepancy, classify blocking findings and allow one focused correction before escalation. Python checks structure, references and duplicate IDs. Return clarification needed, ready for review or blocked.
- **UI/UX.** Define a concise story, visual direction, shared design tokens, complete page inventory, navigation, interaction IDs, preconditions, observable outcomes and recovery. Include loading, empty, invalid and success states where relevant. Specify keyboard order, visible focus, labels, non-color cues, contrast, touch targets and adaptive layouts. Both outputs share one approval screen before architecture.
- **Architecture.** Design a modular monolith. Trace each need through pages, APIs, business rules, stored data and observable results. Describe entity types, UUID identifiers, relations, constraints, indexes, persistence, deletion, migrations, queries, routes, errors and permissions. Include a compact system diagram. Do not introduce unrequested accounts or fixed feature categories.
- **Adaptive review.** A cohesive app uses one design call and independent global review. For complex apps, the global model groups features by behavior and risk, establishes shared interfaces and coordinates focused calls. Consolidate and review globally. Add selected or full feature reviews according to consequences and dependencies, never raw counts. A reviewer can escalate depth once. Review affected groups and consumers on revisions.
- **Specification assembly.** Python links validated source sections into a versioned Project Specification without model rewriting. Keep draft and approved sections distinct. Each feature links scope, exclusions, stories, requirement and interaction IDs, dependencies, contracts and verification expectations. Validate coverage and references before planning. A Markdown export is a read-only snapshot.

### 4. Planning and parallel work

Python derives feature tickets from the specification. The Global Planner reads a compact overview and retrieves scoped details. Choose one call for simple applications or plan shared infrastructure and ownership before parallel feature calls. Python consolidates results. The Orchestrator reviews both architecture and plan for coverage, contradictions and safe parallelism. Return gaps to their owners before affected coding begins.

Each specialist ticket assigns one logical unit to one owner and may cover multiple related files. Include expected imports, exports, exact interfaces, required behavior, prohibited changes and verification criteria. A contract dependency permits implementation against a pending provider. An execution dependency waits for a real result. Preserve cycles and missing references as blockers.

Use Pending, Ready, In Progress, Submitted for Review, Changes Requested, Verified, Blocked and Cancelled. Written files alone cannot verify a ticket. A feature needs all required specialist tickets verified and current runtime evidence. Schedule eligible work as capacity opens. Share three concurrent model calls across the project, including nested calls.

Python builds scoped briefs from verified paths, symbols and contracts. Mark planned exports as pending. Resolve missing facts through context requests without charging a repair. Reopen affected work after feedback, preserve unrelated IDs and reject stale submissions against relevant input versions.

### 5. Shared coding framework and ownership

Use an abstract CodingAgent with Database, Backend and Frontend subclasses. Centralize ticket validation, relevant reads, proposed changes, guarded writes, evidence, repair and budgets. Specialize prompts, scoped tools, validators and result details. Use templates for predictable infrastructure. Stage changes before application, enforce one writer per file and verify permissions and revisions again before accepting results.

Allow local helpers, names, compliant algorithms and presentation techniques inside assigned files. Escalate scope expansion, dependencies, shared interfaces and behavioral changes. Review sensitive data, permissions, migrations, repeated failures, uncertainty and cross-feature changes with the model. The Orchestrator may make authorized, recorded local typo, import or configuration corrections. Delegate business logic and multi-owner edits. Reverify every code change.

| Owner | Delivery contract |
| --- | --- |
| Database | Synchronous SQLAlchemy 2.x with SQLite, reusable typed queries and versioned Alembic migrations. Match approved fields exactly. No independent commits. Preserve applied migrations, serialize migration ordering and test upgrades with existing synthetic records. |
| Backend | Python, FastAPI, Pydantic v2 and Uvicorn. Implement every assigned contract, including tickets with more than three routes. Own validation, authorization, business transactions, rollback and safe responses. Use Database queries. Register API routes before serving the frontend from the same container. |
| Frontend | Vanilla HTML, CSS and JavaScript with distinct files per approved page. Share design tokens, repeated components and API utilities. Map every interaction to its control, handler, relevant API, success, failure and evidence. Keep responsive layouts, keyboard access, recoverable errors and duplicate-submit prevention. |

Only include authentication when approved. Use established password hashing, server-side sessions, cookies, expiry, logout and CSRF protection. Enforce access on the server. Keep secrets out of source, browser storage, logs and responses. Standardize safe error codes, messages and details. Use local assets where practical. Never deliver mock functionality.

### 6. Independent tests and verification

**Testing** may begin alongside Planning after specification validation. Use approved behavior, original requests, answers and contracts independently of Planner tickets and implementation code. Generate structured API and browser scenarios using controlled actions and assertions. Use a single call for simple work or global coverage planning, focused groups and cross-feature consolidation for complex work.

Map each required outcome and interaction to stable scenarios with synthetic prerequisites. Cover positive, negative, boundary, authorization, persistence, responsive and cross-feature behavior. An independent Test Reviewer checks completeness and assertion quality before one focused correction cycle. Retain invalid mandatory cases as blockers. Only Testing proposes changes, with independent review against approved scope. Preserve regressions and report inconsistent outcomes.

**Integration** is read-only Python. Index the complete generated app per revision. Check a changed ticket, its providers and affected consumers, then require full validation before final Runtime. Compare source with the specification, tickets and manifests. Check ownership, missing or placeholder deliverables, parsed imports and exports, dependencies, registered routes, models, migrations, pages, assets and interaction mappings. Report errors, warnings, unverified conditions and blockers with expected and observed evidence, locations and owners. Require live evidence for statically uncertain behavior. Never repair or dismiss findings through a model.

**Runtime** is deterministic. Require structural readiness, validated coverage and Docker. Build once per invocation from delivered source and declared dependencies. Use a fresh isolated app container, network and temporary database with resource and time limits. Keep host secrets and the Docker socket inaccessible. Initialize once. Check readiness, database access, health and homepage before continuing. Never run generated code directly on the host.

1. Run sequential feature checks with HTTPX and Playwright, followed by cross-feature journeys. Verify live OpenAPI, error handling, permissions, transactions and persisted outcomes. API success cannot prove browser behavior.
2. Reuse the app and browser process. Isolate independent scenarios with fresh contexts, clean sessions and targeted synthetic record cleanup. Keep state within a journey. Use separate temporary databases for destructive and migration checks.
3. Run complete Chromium journeys primarily at 1440 × 900. Check every layout and critical responsive interactions at 768 × 1024 and 390 × 844. Check keyboard use, labels, overflow, broken assets, contrast, console errors and obstructed controls. Capture screenshots and failed journey traces.
4. Continue independent checks after failures. Mark unsafe or dependent checks blocked. Preserve sanitized evidence, IDs, versions, timings, expected and actual results and likely owners. Always clean up owned containers, networks and volumes before returning to the Orchestrator.
5. Return PASSED, PASSED_WITH_WARNINGS, FAILED or BLOCKED. Missing Docker blocks verification. Skipped mandatory checks, stale evidence, missing outcomes and broken interactions prevent success. Never retry a functional assertion until it passes.

### 7. Recovery, limits and completion

Group findings by cause and route known defects to responsible specialists. Escalate ambiguous causes for judgment. Preserve evidence and distinguish infrastructure outages from code errors. Escalate recurring failures early to an independent specialist, then revisit the affected plan or architecture. Do not ask users to debug. After repairs, recheck Integration and start a fresh verification run on the revised source.

| Configurable starting limit | Value |
| --- | --- |
| Malformed output corrections | 2, subject to stricter specialist rules |
| Context requests per ticket | 3 |
| Specialist repair attempts per issue | 2 |
| Independent diagnoses per issue | 1 |
| Targeted replanning cycles per issue | 2 |
| Full verification attempts per revision cycle | 3 |
| Input plus output tokens | 8,000 per decision, 30,000 per coding ticket, 100,000 per feature group, 300,000 per build |

Reserve capacity for review and recovery. Treat token limits as evaluation hypotheses. Detect repetition using failure signatures, state versions and attempt history. Record meaningful decisions with trigger, evidence, rationale, assignment, outcome, duration and cost.

Generate a short README in Python from verified Docker run instructions. The completion gate requires approved scope, verified tickets, passing current Integration and Runtime evidence, full mandatory coverage, accurate instructions, preserved data or authorized loss and no mandatory blocker. Only COMPLETED and COMPLETED_WITH_WARNINGS promote a working version. Cosmetic concerns can be warnings. Reject promotion on FAILED, CANCELLED or BUDGET_EXHAUSTED. WAITING_FOR_USER and recoverable BLOCKED may resume within the live process.

## Testing Decisions

Test observable behavior at three approved boundaries. Assertions should survive refactoring of prompts, internal call order and private helpers. Existing scripted-model graph tests, build API and interrupt tests, fake app runners, contract fixtures, browser checks and Docker integration tests provide the starting patterns.

| Boundary | Required evidence |
| --- | --- |
| Public build and resume flow | Use scripted specialists through the existing public build interface. Assert visible progress, approval pauses, permitted work, resulting files, outcomes and preservation of the previous app. |
| Specialist entry points | Supply controlled assignments and fixtures through the same public entry points used by the graph. Score observable outputs, coverage, permissions, failures, latency and cost. |
| Disposable Docker execution | Run representative working and defective apps through the actual verifier. Assert user-visible behavior, defect detection, isolated data, one setup per run and cleanup on every exit. |

### Foundation acceptance examples

1. A clear calculator request skips clarification, receives one scope review and produces no account system. No architecture starts before approval.
2. A vague task-manager request pauses for grouped answers. An old answer cannot resume a new round. Resuming the correct round does not replay an earlier model call or write. A fresh process cannot restore unfinished runs.
3. A user adds a feature mid-build. A changed assignment cannot apply stale files. Unaffected work continues with unchanged ownership.
4. Backend and Frontend start against an agreed pending interface. Missing exports block integration. Concurrent writes to the same file are rejected.
5. A Planner omission cannot erase an approved requirement from Testing. A missing checkbox fails browser coverage even when its API passes.
6. A task marked complete stays complete after refresh. A fake success message with no write fails. A failed multi-write operation leaves no partial changes.
7. A failing second feature leaves independent later checks runnable. Evidence survives cleanup. A repair receives a fresh run and earlier results cannot authorize delivery.
8. Docker unavailable yields a clear blocker, zero code repair attempts and no host fallback. Cancellation and exhausted budgets preserve the last verified version.
9. A model attempting to waive a mandatory check cannot promote the build. A cosmetic warning with all required behavior verified can pass.
10. An attempted destructive schema change requires explicit approval. A clean upgrade preserves existing synthetic records and verification data never reaches the delivered app.

### Evaluation and release criteria

Start with about 20 hand-checked cases per specialist and reviewer and 30 simulated Orchestrator cases. Evaluate controller rules and model judgment separately and together. Compare adaptive architecture and planning against simple baselines. Check reviewer catches and false positives with both clean and flawed drafts. Score Testing against seeded defects and correct apps. Keep held-out cases and record baselines before considering offline prompt optimization.

Require zero unauthorized edits, critical security violations, unapproved data loss or false promotions in the evaluation suite. Detect every seeded mandatory Runtime failure. Require current evidence for every mandatory interaction. Track coverage, unnecessary calls, regression rate, repair effectiveness, latency and token use. Report unmeasured targets as such until evaluated.

## Out of Scope

- Durable Software House run history, cross-process checkpoint restoration, long-term agent memory, retrieval systems and storage backend selection.
- A dedicated Triage and Repair agent, a separate Docs agent or a Finalization node.
- Cloud deployment, native mobile apps, alternative generated stacks, live coding previews and mandatory vision-model review.
- Automatic prompt optimization, implementation work or rollout under this design approval.

## Further Notes

The foundation follows existing decisions on local browser use, Docker isolation, UUID entity identifiers, single active builds and a shared UI design. It narrows earlier behavior in four places. The Orchestrator owns user pauses, in-memory checkpoints last only for the current process, failed verification cannot promote a preview, and unavailable Docker blocks acceptance. Existing durable records must not be deleted as part of deferring storage.

Recommended delivery order after separate approval is shared contracts and state, controller and specialist registry, scope and design, planning and coding, independent verification, then end-to-end evaluation. The later memory review will define durable snapshot retention, agent recall, restart semantics and migration of stored runs.
