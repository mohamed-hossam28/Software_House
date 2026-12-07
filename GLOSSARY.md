# Software House

A multi-agent pipeline that turns a product request into a generated codebase: requirements, architecture, a plan, code from three coding agents working in parallel, then integration checks and repair.

## Language

### Pipeline

**Build run**:
One attempt to turn a submitted prompt into a generated codebase. It includes any clarifications, the generated files, and the verification outcome.
_Avoid_: project (when referring to a single attempt)

**Clarification round**:
One batch of questions from the Requirements agent and the user's answers. A Build run waits for those answers before continuing.
_Avoid_: human step, approval round

**Coding agent**:
One of the three agents (database, backend, frontend) that run in parallel after the Planner, each writing only the files it owns through the coding loop. The Docs agent is not a Coding agent: it borrows the backend Coding agent's single-file path for one file.
_Avoid_: worker, code generator

**Docs agent**:
The agent that runs after Integration and writes the project README from the final, repaired files, so the README documents the code that ships. It owns no planned file: the Planner never plans a README.
_Avoid_: README agent, documentation generator

**Write refusal**:
The safe-write guard's refusal to write a file whose content looks corrupted, recorded with its reason until the file is written. A retry of that file carries the reason so it avoids the same mistake.
_Avoid_: rejected write, write failure, corrupt write

**Dismissed finding**:
A static-check error finding that Integration's repair step declared a false positive instead of changing the code, with a reason and evidence: code quoted from the file that shows the checker is wrong. A declaration whose evidence is missing, is not in the file, or does not show what the finding asks for is rejected and the finding stays open. A dismissed finding is reported with its reason and evidence, never counted as repaired, and no longer fails the verdict.
_Avoid_: ignored finding, suppressed finding, waived error

**Test agent**:
The agent that writes Acceptance scenarios from the requirements and the architecture's contracts alone, in parallel with the Coding agents and without seeing their code. It owns the scenarios, never the app's files.
_Avoid_: tester, QA agent, test writer

### Runtime verification

**App preview**:
A running instance of the generated app that the user can open locally after a Build run finishes, regardless of its verification outcome. It starts without data created by verification.
_Avoid_: test instance, deployment

**Runtime verification**:
The stage after Integration that starts the generated app in isolation and checks how it behaves: Smoke checks first, then Acceptance scenarios, with failures sent to Failure triage.
_Avoid_: runtime checks, dynamic checks, e2e stage

**Smoke check**:
A fixed check of the running app that needs no LLM, such as the app answering its health route, every contract route existing, or every asset the HTML links being served.
_Avoid_: fixed check, sanity check

**Acceptance scenario**:
One black-box test of the running app written by the Test agent: a sequence of HTTP steps, each with what it sends and what the contract says must come back.
_Avoid_: test case, HTTP test, API test

**Failure triage**:
The verdict on a failed Acceptance scenario: whether the app's code is wrong, so it goes to the owning Coding agent for repair, or the scenario is wrong, so it goes back to the Test agent.
_Avoid_: failure classification, blame

### Workspace

**Layer root**:
The fixed directory under `output/` that one layer runs from: `output/backend/` or `output/frontend/`. Every import inside a layer is relative to its Layer root, and database code lives under the backend's.
_Avoid_: backend root, app root, project root

### Architecture

**Persistence Contract**:
The architecture's fixed answer to how the generated app stores data: which database, ORM and SQL dialect, where models live, how the schema is created, and the one connection module every file reaches it through. Every run has exactly one.
_Avoid_: DB config, database settings, ORM map

**Entity Contract**:
The architecture's field-level data model: each persisted entity's name, table and fields, every field typed from a closed vocabulary that maps to its ORM column, schema and route-parameter types. The database and backend Coding agents both code against it, so a field's type is decided once. Unlike the Persistence Contract, which fixes how data is stored, the Entity Contract fixes what is stored.
_Avoid_: schema, data model, entity list

### Plan

**Code Manifest**:
The Planner's set of File Manifests: every file the run will produce.
_Avoid_: manifest (on its own), file plan

**File Manifest**:
The Planner's record of one file to produce: its path, owning coding agent, purpose, exports, and whether it is Written. Each file has exactly one owning coding agent.
_Avoid_: manifest entry, file entry, file contract

**Planned Content**:
A File Manifest's content fixed by the Planner, written verbatim without the LLM.
_Avoid_: deterministic content, template, stub

**Written**:
A File Manifest is Written once its owning coding agent has produced its content. It is the only signal that a planned file is done.
_Avoid_: completed, done, in progress
