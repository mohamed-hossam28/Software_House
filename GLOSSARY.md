# Software House

The Orchestrator coordinates specialists that turn a product request into a verified application and its source code.

## Language

### Pipeline

**Build run**:
One attempt to turn a submitted prompt into a generated codebase. It includes any clarifications, the generated files, and the verification outcome.
_Avoid_: project (when referring to a single attempt)

**Project state**:
The shared record of a project's requirements, architecture, tasks, dependencies, progress, verification results, and reasons for assignments, rejected results, and revisions. It references generated files and evidence. In the foundation, this record lasts for the current process.
_Avoid_: agent memory, build history

**Build checkpoint**:
A point after a task review from which a paused Build run can resume within the same running process. Durable recovery is deferred.
_Avoid_: autosave, file snapshot

**Agent entry point**:
The shared way to invoke an agent during a Build run or an independent Agent evaluation.

**Agent evaluation**:
A check of one agent against representative inputs and expected outcomes, independent of a full Build run.

**Evaluation baseline**:
The reference results for an agent before a change, used to judge whether the change improves its performance.

**Requirements agent**:
The specialist that clarifies what users want and describes the expected behavior, assumptions, exclusions, and acceptance criteria for review.

**Research suggestion**:
A possible product choice informed by external research. It stays outside the requirements until the user confirms it.

**Requirements node**:
The single point where the Orchestrator requests requirements discovery, revision and independent review.

**Requirements Reviewer**:
The specialist responsible for independently checking a draft for completeness, consistency, and alignment with the user's request and answers. It reports gaps, conflicts, and unsupported additions without changing the draft.

**Requirements status**:
The status of the whole Requirements node. Needs clarification means user input is needed, Ready for review means an independently checked draft is available, and Blocked means a problem prevents progress.

**Requirement ID**:
A stable identifier that links a requirement across revisions, even when its wording changes.

**Acceptance criteria**:
Observable outcomes that define when a requirement is met. The Test agent uses them to derive Acceptance scenarios.

**Starter feature set**:
A small group of suggested features that gives the user a starting point for clarifying a broad request. These suggestions become requirements only when the user approves them.

**Clarification round**:
One batch of up to ten questions from the Requirements agent and the user's answers. A Build run waits for those answers before continuing.
_Avoid_: human step, approval round

**Orchestrator**:
The sole coordinator of specialist assignments, reviews, user decisions and delivery. It applies mandatory rules and uses judgment to resolve ambiguous choices.
_Avoid_: coordinator, supervisor

**Specialist invocation**:
One assignment to a specialist, paired with its result and bounded by a specific revision, permissions and resource allowance.

**Context request**:
A specialist's request for missing information needed to complete an assignment. Supplying an existing fact does not count as a repair.

**Staged change**:
Proposed file content held apart from the project until ownership, scope and version checks pass.

**Stale result**:
A submission whose relevant requirements, assignment or dependencies have changed since dispatch.

**Decision history**:
The record of what triggered each coordination decision, what evidence supported it and what happened afterward.

**Completion gate**:
The mandatory checks that determine whether the current application can replace the last working version.

**UI/UX agent**:
The specialist that translates reviewed requirements into a user story and a consistent web experience across pages.
_Avoid_: UI agent, UX agent

**Page inventory**:
The complete list of pages needed for the proposed user journeys, including how users reach and leave each page.

**Interaction ID**:
A stable reference connecting a user action on a page to its requirement, expected outcome and evidence from the running app.

**Frontend Agent**:
The coding specialist that turns the approved design and interaction requirements into connected, working web pages.

**Interaction mapping**:
The link from an Interaction ID to the page control that triggers it, the action it performs, the expected outcomes and the evidence that those outcomes occurred.

**Design token**:
A named visual choice, such as a color or spacing value, shared across pages to keep the design consistent.

**Feature group**:
A set of related requirements designed together because they share a user journey, business rules or data. Its scope comes from the approved project requirements.

**Architecture Reviewer**:
The independent specialist that checks whether the proposed architecture supports the required behavior and whether its parts work together.

**Coding agent**:
A specialist that implements a Planner ticket dispatched by the Orchestrator. Database, Backend and Frontend share a common workflow and can run in parallel when dependencies and file ownership allow.
_Avoid_: worker, code generator

**Backend Agent**:
The coding specialist responsible for the generated application's API, business rules, access decisions and transaction boundaries. It uses the Database agent's query operations.

**API Contract**:
The agreement between an API provider and its callers covering the operation, permitted inputs, access requirements and observable success and failure responses.

**Run instructions**:
The part of the delivered README that tells the user how to start the generated application locally.

**Write refusal**:
The safe-write guard's refusal to write a file whose content looks corrupted, recorded with its reason until the file is written. A retry of that file carries the reason so it avoids the same mistake.
_Avoid_: rejected write, write failure, corrupt write

**Integration**:
The read-only check that compares generated files and their connections with the architecture, plan and assigned tickets.

**Targeted validation**:
A check of a changed ticket, its providers and affected consumers across feature boundaries. It uses the complete project as context.

**Full validation**:
The Integration check of the entire assembled application against its agreed contracts before final verification.

**Integration finding**:
A discrepancy between a promised deliverable or interface and the generated application, reported to the Orchestrator for resolution.

**Test agent**:
The independent specialist that derives and maintains acceptance scenarios from approved requirements and contracts, including behavior missing from the plan. It owns the suite and hands it to Runtime for execution.
_Avoid_: tester, QA agent, test writer

**Test Reviewer**:
The independent role within Testing that checks whether the suite covers required behavior and detects incorrect outcomes.

**Coverage matrix**:
The record linking requirements, interactions and expected outcomes to the scenarios that check them. A coverage entry alone does not establish that a check passed.

**Acceptance test suite**:
A versioned collection of acceptance scenarios, their prerequisites and expected results for a particular specification.

**Scenario priority**:
Whether a scenario is mandatory for approval or advisory. Its execution status separately records what happened during verification.

**Regression scenario**:
A retained check that reproduces a previously missed defect and verifies the behavior expected after repair.

**Mutation testing**:
An evaluation of how well a suite detects deliberately introduced defects compared with its behavior on a correct application.

### Runtime verification

**App preview**:
The locally available working version. Only a successful Build run replaces the previous version. It starts without data created by verification.
_Avoid_: test instance, deployment

**Clean build**:
A build of the current deliverable source and its declared dependencies in a fresh Docker container without leftover state. Cached layers are valid only when they match the current inputs and preserve isolation.
_Avoid_: incremental build, previous build

**Runtime verification**:
The check of the running application against health expectations and acceptance scenarios through the API and browser. Results and failures return to the Orchestrator.

**Verification run**:
One invocation of Runtime for a specific build. Feature checks share one isolated environment from setup through cleanup and produce a consolidated report.

**Scenario isolation**:
Each independent scenario starts with known data and session state regardless of earlier results, while the application stays running. Destructive checks use separate disposable data. Steps in a single journey retain the state needed to complete it.

**Smoke check**:
A fixed check of the running app that needs no LLM, such as the app answering its health route, every contract route existing, or every asset the HTML links being served.
_Avoid_: fixed check, sanity check

**Acceptance scenario**:
A reproducible sequence of actions and observable expected outcomes that checks an approved behavior through the browser or API of the running application.
_Avoid_: test case, HTTP test, API test

**Failure triage**:
Determining the cause of a failed check and who can resolve it. A failing check alone does not establish which specialist is responsible.

### Workspace

**Layer root**:
The fixed directory under `output/` that one layer runs from: `output/backend/` or `output/frontend/`. Every import inside a layer is relative to its Layer root, and database code lives under the backend's.
_Avoid_: backend root, app root, project root

### Architecture

**Database Agent**:
The coding specialist responsible for the generated app's schema and reusable data access operations. The Backend agent owns the business decisions that use those operations.

**Query Contract**:
The agreed inputs, results and failure behavior of a reusable data operation shared by the Database and Backend agents.

**Business Transaction**:
A set of changes that must succeed or fail together to complete one business operation. The Backend agent determines its boundaries.

**Schema Migration**:
A versioned change that moves an existing database from one schema to the next while preserving records unless the user explicitly approves data loss.

**Persistence Contract**:
The architecture's fixed answer to how the generated app stores data: which database, ORM and SQL dialect, where models live, how the schema is created, and the one connection module every file reaches it through. Every run has exactly one.
_Avoid_: DB config, database settings, ORM map

**Entity Contract**:
The architecture's field-level data model: each persisted entity's name, table and fields, every field typed from a closed vocabulary that maps to its ORM column, schema and route-parameter types. The database and backend Coding agents both code against it, so a field's type is decided once. Unlike the Persistence Contract, which fixes how data is stored, the Entity Contract fixes what is stored.
_Avoid_: schema, data model, entity list

**Project Specification**:
The versioned description of a generated app that connects approved user needs and UI/UX decisions to the reviewed architecture and expected outcomes. The Planner uses it to determine the work needed.

**Feature section**:
The part of the Project Specification that connects a feature's scope, exclusions and acceptance criteria to its interactions, design, dependencies and verification expectations.

**Specification version**:
A particular combination of source revisions, feature mappings and validation status. A draft can grow as specialists return work, and only a complete, validated version is ready for Planning.

**Specification export**:
A readable snapshot of a Specification version for inspection or documentation. It carries no authority to change the approved scope.

### Plan

**Planner**:
The specialist that turns the validated Project Specification into coordinated work for the Orchestrator to review and assign.

**Global Planner**:
The part of the Planner responsible for choosing how to divide planning work and coordinating shared interfaces, ownership and dependencies across features.

**Feature ticket**:
A work record for a feature in a specific Specification version. It links the feature's scope and acceptance criteria to the assignments needed to deliver it.

**Specialist ticket**:
One logical unit of work for one specialist, which may span several related files. Its stable ID links the assignment to its specification version, scope, dependencies and verification criteria.

**Shared infrastructure ticket**:
A ticket for common work that multiple features can depend on without assigning the same work repeatedly.

**Contract dependency**:
A dependency satisfied for implementation once the participating specialists agree on an interface. The provider can still be building the underlying behavior.

**Execution dependency**:
A dependency that requires an upstream result to be available before the dependent work can proceed.

**Ticket status**:
The current state of a ticket under the Orchestrator's control. The states are Pending, Ready, In Progress, Submitted for Review, Changes Requested, Verified, Blocked and Cancelled.

**Verified**:
A ticket status indicating that the required checks have passed. For a feature, every required specialist ticket must be Verified and current runtime evidence must demonstrate the acceptance criteria.

**File scope**:
The set of files an agent has explicit permission to create or modify for an assignment. Only the Orchestrator can authorize and record changes to that set.
_Avoid_: workspace access, file ownership

**Coding brief**:
The Orchestrator's assignment to a Coding agent for a planned task. It identifies applicable requirements, deliverables, interfaces, file paths, available or pending dependencies, and behavior constraints.
_Avoid_: coding prompt, task dump

**Code Manifest**:
The Planner's set of File Manifests: every file the run will produce.
_Avoid_: manifest (on its own), file plan

**File Manifest**:
The Planner's record of one file to produce, including its path, purpose, imports, exports, version, and whether it is Written. Each file has exactly one owning Coding agent.
_Avoid_: manifest entry, file entry, file contract

**Planned Content**:
A File Manifest's content fixed by the Planner, written verbatim without the LLM.
_Avoid_: deterministic content, template, stub

**Written**:
A File Manifest is Written once its owning coding agent has produced its content. This records file production only. The associated ticket still requires verification.
_Avoid_: completed, done, in progress
