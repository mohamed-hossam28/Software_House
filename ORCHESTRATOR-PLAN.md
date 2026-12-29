# Orchestrator design plan

**Foundation design consolidated.** See the [foundation specification](FOUNDATION-SPEC.md). Thirteen reviews are complete. Persistent storage and memory and the dedicated Triage and repair component are deferred. Implementation needs separate approval.

## Workflow architecture

LangGraph remains the execution engine. Python handles predictable coordination and routing, manages project state, and validates results. The Orchestrator uses the LLM only for judgment, such as resolving ambiguous routing or assessing a specialist’s work. The Orchestrator can dispatch tasks in parallel when dependencies allow and return work to specialists with feedback for revision and another review.

To limit the impact of model hallucinations, LangGraph enforces deterministic Python rules for every project. These rules check dependencies and approvals, enforce retry limits, and require evidence that all mandatory checks passed on the latest code before declaring success. The LLM cannot override a failed check or waive missing evidence. Minor cosmetic issues may remain nonblocking warnings when all mandatory checks pass.

Every agent, including the Orchestrator, returns structured results, problems, and next steps. Python validates each output before the workflow uses it.

The redesign covers the entire workflow. The existing fixed graph topology places no constraints on the new design.

## Orchestrator decisions

[Open the whole-graph sketch](ORCHESTRATOR-GRAPH.svg)

### Decision path and context

1. Expose one Orchestrator node with a Python controller and one configurable model for judgment. Separate scheduling, context assembly, validation, review, recovery, budgets, policies, schemas, prompts and evaluations in its directory.
2. Python handles known routes, approvals, ticket readiness, known missing exports and acceptance. Call the model for ambiguity, substantive feedback, conflicting requirements, complex failures and semantic reviews.
3. Accept only structured decisions from a closed vocabulary. Use DISPATCH_AGENT, DISPATCH_PARALLEL, REQUEST_CLARIFICATION, REQUEST_APPROVAL, ACCEPT_RESULT, REQUEST_REVISION, APPLY_LOCAL_FIX, REPLAN, REARCHITECT, RUN_INTEGRATION, RUN_VERIFICATION, PAUSE or COMPLETE. Pydantic checks structure and Python checks permission and current prerequisites before execution.
4. Select prompts by decision type, covering specialist, architecture and plan reviews, change impact, diagnosis, recovery and feedback interpretation.
5. Default model context includes the objective, relevant approved requirements, compact project summary, active features and tickets, dependencies, latest results, open problems, relevant decisions, remaining budgets and permitted actions. Retrieve more only when needed.
6. Build specialist briefs in Python from the specification, tickets, manifests and verified source. Use model judgment only for additional context selection when needed.
7. Accept structured NEEDS_CONTEXT requests naming the ticket, information and reason. Retrieve existing facts automatically. Route missing decisions through Architecture or Planning. Legitimate requests do not consume code repairs.

### Review and authority

8. Review every result for structure, then contracts, ownership and dependencies. Add model review for semantic judgment as needed.
9. Always review Architecture and Planner outputs overall with the Orchestrator model. Review Requirements for unresolved concerns, UI/UX for conflicts, Testing for coverage concerns, coding for risk and Integration or Runtime for ambiguous findings. Never waive mandatory checks.
10. Trigger extra coding review for authentication, authorization, possible data loss, migrations, shared interfaces, multi-feature changes, recurring failures, conflicting evidence, specialist uncertainty or unfamiliar risks.
11. Coding agents choose local names, private helpers, compliant algorithms, CSS techniques and organization inside assigned files. Require authorization before adding dependencies, expanding file scope, changing public contracts or deviating from schema or behavior. Obtain required product approval before adding features or changing scope.
12. Limit direct Orchestrator edits to unambiguous local corrections such as typos, import paths, obvious naming errors and configuration references. Require exclusive file permission, recorded evidence and revalidation. Delegate business logic, authentication, persistence, shared contracts and multi-owner changes.

### Scheduling and feedback

13. Build a dependency graph from validated tickets. Python dispatches eligible work and escalates ambiguity, contradictions or replanning needs.
14. Default to three concurrent model calls per project, configurable. Count nested Architecture and Planning calls against the same allowance.
15. Schedule newly ready work as capacity and dependencies permit without waiting for unrelated tickets.
16. Stage proposed file contents per assignment. Validate scope, ownership, versions and changes before applying them together. Avoid per-ticket branches.
17. Reject stale submissions against the relevant specification, ticket and dependency versions. Preserve results unaffected by unrelated changes.
18. The Orchestrator handles all user communication through LangGraph interrupts and resumes the correct specialist. Requirements owns its interview logic.
19. Request approval for initial combined scope and story, new features, changed requirements or significant behavior changes, unresolved product decisions and possible data loss. Keep technical choices internal.
20. Classify feedback by impact. Route local styling to Frontend, navigation through UI/UX, new features through scope review and affected design and planning, business rule changes through Requirements and reported defects through verification. Require explicit approval for data loss. Route every handoff through the Orchestrator.
21. Generate plain-language progress in Python from real ticket states and milestones. Distinguish submitted work from verified completion.

### Recovery and configurable starting limits

22. Route clear missing query implementations to Database, missing routes to Backend, missing controls to Frontend, invalid scenarios to Testing, incomplete tickets to Planner and contradictory design to Architecture. Block Docker-dependent checks during outages. Use model diagnosis for uncertain causes.
23. Group related findings by cause. Correct upstream defects before their consequences and dispatch independent fixes in parallel.
24. Start with two malformed-output corrections, three context requests per ticket, two specialist repairs per issue, one independent diagnosis per issue, two targeted replanning cycles per issue and three full Runtime attempts per revision cycle. Preserve stricter specialist limits, escalate repeated failures early and enforce overall budgets.
25. Experimental token caps include input and output across relevant calls. Start at 8,000 per decision, 30,000 per coding ticket, 100,000 per feature group and 300,000 per project build. Reserve capacity for review and recovery. Tune using measured quality, usage and cost.
26. Compare failure signatures, affected files, relevant state versions and prior attempts. Escalate unchanged repeated decisions without progress.
27. Pause only infrastructure-dependent work during an outage. Preserve progress, explain the blocker and continue safe independent tasks.

### Graph and delivery

28. Use START → Orchestrator and Orchestrator → END. Each public specialist returns only to the Orchestrator. Internal subgraphs stay private. Parallel results also return through the controller.
29. Register each specialist with its public entry point, input and output schemas and capabilities.
30. Use shared Pydantic envelopes extended per role. Inputs carry invocation, project, revision, agent and assignment identifiers, context references, permissions, dependencies and budget. Outputs carry invocation ID, status, proposed deliverables, evidence, blockers, problems, tokens and recommended action.
31. Allow controlled state, specification and manifest updates, registry and source reads, restricted local edits, scheduling, validators, runtime report access and decision history reads and appends. Exclude direct web search and unrestricted shell execution.
32. Record each meaningful decision with revision, trigger, evidence, action, concise justification, assigned specialist, result, status, cost and duration.
33. After verification generate the README using Python. Before promotion require approved scope, verified mandatory tickets, current Integration and Runtime passes, complete mandatory coverage, current evidence, accurate README instructions, no mandatory blockers and preserved data or documented approval for any loss.
34. Only COMPLETED and COMPLETED_WITH_WARNINGS promote a new version. WAITING_FOR_USER and recoverable BLOCKED can resume. Distinguish BUDGET_EXHAUSTED, FAILED after exhausted recovery and CANCELLED by the user. Preserve the last working app on unsuccessful outcomes.
35. Start with about 30 hand-checked cases using simulated specialist results. Evaluate Python rules, model judgment and their combination separately. Cover success, incomplete requirements, missing approvals, architecture conflicts, invalid plans, concurrency conflicts, unauthorized changes, stale work, misrouted repairs, loops, Docker outages, feedback, coverage gaps, exhausted budgets, attempted bypasses and resume after interruption. Measure routing, unnecessary calls, recovery, blocked invalid decisions, cost, latency and completion accuracy.

## V1 user journey

V1 is a small learning project. Keep the user experience simple.

1. **Before the build**, the user reviews the scope and lightweight UI/UX story together and approves both in one step before architecture begins.
2. **During the build**, the user sees progress and can select **Add feedback** to report a forgotten requirement. The Orchestrator pauses only affected tasks and applies the existing approval rules. Unaffected work continues. There is no live preview of the code in progress.
3. **After the build**, the user can try the working app and request changes.

## Data preservation

The system preserves existing user data by default. Any change that would cause data loss requires explicit user approval before it proceeds.

## Project information

- **Project state** records requirements, architecture, decisions, tasks, dependencies, progress, and verification results. Its concise decision history explains why the Orchestrator assigned work, rejected results, or requested revisions.
- **File manifest** records each file’s purpose, owner, imports, exports, and version.
- **Foundation storage** uses a replaceable in-memory store for serializable Project state and checkpoints. Reference large artifacts outside the model context. Generated source files and the generated application database remain distinct from builder state. Durable storage and cross-run agent memory are deferred.

Requirements, tasks, and outputs are versioned. Each result identifies the input versions it used. Before merging a result, Python compares those versions with the current inputs and rejects the result if any input changed.

## Build checkpoints

Save an in-memory checkpoint after each task review. A paused run can resume from a valid checkpoint while the process lives. Warn that terminating the process loses unfinished progress. Defer durable snapshots and restart recovery.

## V1 delivery

Users receive the generated source code and can run the application locally in Docker. V1 excludes cloud deployment. The local app runs separately from the disposable containers used for verification.

## Verification environment

Keep the existing Docker runner for generated app verification. Install the app’s dependencies and run generated code inside isolated, disposable containers using temporary test data. Never install those dependencies or run generated code directly on the host.

Verify a clean build in a fresh Docker container using only the current source files intended for delivery and their declared dependencies. No files, data, or runtime state may carry over from earlier runs. Docker may reuse cached layers only when they match the current build inputs and introduce no leftover state.

## Success criteria

The Test agent independently derives acceptance tests from approved requirements and their success and failure criteria. Coverage must include requirements even if the Planner omitted them.

Coding agents cannot weaken or bypass requirement-based acceptance tests. Every test change requires independent review against the approved requirements before acceptance. After each fix, rerun the tests to confirm the repair and check for regressions in previously working behavior.

The system keeps the last working version of the app available until its replacement passes all mandatory checks.

Every code change, including a small correction by the Orchestrator, invalidates earlier verification results. Before declaring success, the Orchestrator must confirm that integration checks and tests pass on the latest code and that the running app passes smoke checks and acceptance scenarios.

The Orchestrator captures the test and integration outputs and reviews both to decide whether the results are acceptable.

## Acceptance and warnings

For every user interaction, the Orchestrator requires runtime evidence that the interaction produced its intended outcome on the latest code. A broken interaction or missing evidence blocks acceptance.

The Orchestrator may accept minor cosmetic issues and report them as warnings. For example, a Save button in the wrong shade of blue may warrant a warning. A Save button that fails to save blocks acceptance. All mandatory checks must still run and pass on the latest code.

The Orchestrator checks the approved interaction inventory against the coverage matrix and current execution evidence. Every required outcome needs a matching scenario and passing evidence from the latest build. An API result alone cannot demonstrate that a browser interaction works.

## Agent directories

Give every agent its own directory under `backend/agents/`. Keep its implementation, instructions, input and output definitions, evaluation code, and dataset together. The Requirements agent and Requirements Reviewer each have their own directory.

Expose a single public entry point per agent. The graph that owns the agent and its standalone evaluation call the same entry point. Keep evaluation code and datasets out of normal graph execution.

Suggested layout for the Requirements agent, repeated for other agents.

```text
backend/agents/requirements/
    __init__.py       # Exposes run to the graph and evaluator
    agent.py          # Implements run and the interview workflow
    prompt.py         # Agent instructions
    schemas.py        # Input and output definitions
    evaluation/
        evaluate.py   # Runs cases and scores results
        cases.jsonl   # Evaluation inputs and expected outcomes
```

## Independent agent evaluation

Each agent design review must define how to evaluate that agent in isolation, including the Orchestrator and each reviewer. Start with about 20 manually verified cases per agent and about 30 for the Orchestrator. Define expected outcomes and minimum quality targets before integration. Combine automated checks with human assessment and save results for regression comparisons. Record a baseline, investigate failures, and retest the affected agent before running the full graph. Full-graph tests still check handoffs and shared state.

Start with the Requirements agent and Requirements Reviewer.

- Use hand-checked user requests and scripted answers. Score functional requirements and nonfunctional constraints separately. Check assumptions, unsupported additions, question relevance, and whether the draft reflects the answers.
- Give the reviewer correct drafts and drafts with known omissions, contradictions, or invented features. Count real defects caught, missed defects, and false alarms.
- Compare the same drafts before and after correction. Record fixes, new errors, added latency, and token cost.

Keep the existing prompt if the baseline meets the agreed targets. If it falls short, check the scoring criteria, inputs, and workflow first. Consider offline DSPy optimization only for prompt-related failures. Evaluate changes on examples held out from tuning.

## Requirements and technology choices

Every question users see, including follow-ups and approval requests, must use everyday language and focus on what the app should do. Agents resolve technical choices internally and use sensible defaults for minor ambiguities.

The Orchestrator sends the Requirements agent the request, relevant existing requirements, and prior clarification answers. If the request is clear, skip the interview and proceed to the combined review with UI/UX. Each clarification question offers a recommendation, alternatives, and a way to answer in the user's own words.

The Requirements agent conducts the interview and drafts requirements. It identifies gaps to decide what to ask next. The Requirements agent reads only the relevant project context and returns proposals through the Orchestrator. Other agents own technical architecture, database design, and implementation.

When the Requirements agent lacks domain knowledge needed to ask a useful question, it can call a controlled web search tool directly. Use generic public queries only. The Python tool must block private user or project information before transmission, enforce a limit of two searches across the entire interview, and log usage and sources for the Orchestrator to inspect. Results return directly to the Requirements agent. No per-search approval or separate research agent is needed.

Use findings to improve questions. A research suggestion enters scope only after the user confirms it.

### Requirements workflow

The Orchestrator calls one Requirements node. Internally, a LangGraph subgraph runs two nodes with separate prompts and contexts. Both start with the same model. Each node can switch models independently through configuration. The Requirements agent drafts and revises. The Requirements Reviewer checks the draft. The subgraph owns routing, validation and correction. Only the Requirements entry point is exposed to the parent graph.

Validate both agents' inputs and outputs with Pydantic. For malformed output, return specific field errors to the producing agent for a targeted retry within the retry budget. Preserve prior answers and the current draft. If validation cannot succeed, report a blocker.

1. Extract requirements, identify gaps and ask the highest-impact questions first. Pause for a batch of answers when needed. Resume the same interview without running the Reviewer on each round.
2. Once the draft is structurally valid and ready, compare it independently against the original request and every clarification answer. For each omission, contradiction or unsupported addition, the Reviewer cites the relevant request or answer, explains the discrepancy and marks whether it blocks approval. It cannot edit the draft or add features.
3. Allow one internal correction cycle. The Requirements agent revises affected content and the Reviewer rechecks it. Return unresolved blockers to the Orchestrator. Preserve nonblocking findings for review.
4. Return the reviewed draft to the Orchestrator for the UI/UX handoff. The user still approves both together before architecture begins.

The public status describes the whole workflow.

- **Needs clarification** pauses for user input with the next question batch.
- **Ready for review** returns a validated, independently reviewed draft with no unresolved blockers.
- **Blocked** returns the unresolved problem and supporting evidence.

Measure confirmed issues caught, false alarms, added latency, and token use to assess the value of this review.

The agent separates requested features, assumptions, and exclusions. Each requirement includes a unique ID, description, intended user, expected behavior, and acceptance criteria.

When requests conflict, explain the incompatible choices in plain language and ask the user to resolve them. For unsupported requests, explain the limitation and offer achievable alternatives. Suggest overlooked behavior, such as recovering a forgotten password, and leave it outside the scope unless the user accepts it.

Before the Orchestrator sends the draft to UI/UX, the Requirements agent describes each complete user journey, including the intended outcome and what happens when an action fails. On revision, preserve IDs for existing requirements and record which requirements were added, changed, or removed.

Python checks for missing fields, duplicate IDs, and unresolved decisions. Flagged defaults can reach the user for review. The Orchestrator can accept the requirements for architecture only after validation passes and the user has resolved or approved all outstanding choices.

For a broad request, the Requirements agent proposes a small starter feature set in plain language. It then asks a short set of questions about what the user wants to keep, change, remove, or add. Use the answers to refine the proposal and ask follow-ups only where an important choice remains unclear. Allow up to three clarification rounds. Ask only the questions needed, up to ten per round. Pause for human input and display the whole batch on one screen with a separate answer field for each question. The user submits the answers together. Resume the Requirements workflow with the answers to update the draft before deciding whether another round is needed. Keep the questions and answers in Project state only. Do not generate a Markdown interview record. After the third round, propose a sensible default for each unresolved product decision. Highlight these defaults in the combined requirements and UI/UX review so the user can revise or explicitly approve them before architecture begins. Suggestions stay provisional until the combined review.

For example, suggest creating, editing, and completing tasks. Ask whether the user works alone or shares tasks with a team before proposing assignment features.

One screen shows the proposed features, assumptions, and user flows in plain language alongside the lightweight UI/UX story. Architecture begins only after the user explicitly approves both together in a single step.

For simplicity, all v1 generated apps use one fixed stack. The frontend uses vanilla HTML, CSS, and JavaScript. The backend uses FastAPI with SQLite. The app runs locally in Docker. Support for additional stacks may come later.

Generated apps use SQLite in v1. SQLite stores data in a file and requires no separate database server, which simplifies setup. The initial stack excludes PostgreSQL.

## UI/UX agent

The Orchestrator alone decides when to invoke UI/UX. The first call normally follows Requirements review. There is no direct edge from Requirements. The Orchestrator can call UI/UX independently for design feedback. Return every result to the Orchestrator for review.

Use one public LangGraph node, one configurable model, Pydantic input and output contracts, and the standard agent directory. Supply reviewed requirements and journeys, plus any style preferences, prior design decisions and relevant feedback. Use curated guidance in the prompt without external tools or a separate reviewer. Reconsider a reviewer only if evaluations show repeated omissions.

### Planned agent prompt

Adapted from UI/UX Pro Max for responsive websites built with vanilla HTML, CSS and JavaScript.

> Design the complete web experience within the supplied scope. Return a design specification. Leave code, screen mockups and native mobile apps out of scope.
>
> 1. Identify the product, audience, context and primary tasks. Honor the user's style preferences. Otherwise choose a fitting direction and briefly explain why. Name a design choice to avoid for this product.
> 2. Define one shared design system. Specify semantic colors with values, typography and fallback fonts, spacing, layout, icons, buttons and form states. Describe only necessary page exceptions. Keep shared patterns consistent.
> 3. Trace every journey through the page inventory. Give each page a stable ID, purpose, requirement IDs, content hierarchy, components, entry points and navigation destinations. Describe applicable empty, loading, success and failure states, including recovery.
> 4. Give each interaction a stable ID, requirement and page references, trigger, preconditions and observable outcomes. Include what happens when input is invalid. Describe what the user sees or can do next.
> 5. Prioritize access and interaction over decoration. Specify keyboard order, visible focus, meaningful labels, inline errors and cues beyond color. Aim for 4.5:1 normal text contrast and 44 by 44 CSS pixel touch targets. Avoid hover-only controls.
> 6. Explain how layouts, navigation and forms adapt from desktop to phone browsers. Preserve every task at narrow widths and avoid page-wide horizontal scrolling. Reserve space for media, respect reduced motion and use motion only to clarify changes.
> 7. On revisions, preserve unaffected IDs and decisions. Update affected pages and interactions, then recheck connected paths and shared styles. Flag missing product decisions for the Orchestrator to route to Requirements. Never invent features.
> 8. Self-check against every supplied journey, including failure paths. Return a short plain-language story and navigation summary for combined user approval, plus the internal design system, page inventory, interactions, changes and unresolved gaps.

### Validation and evaluation

Python checks the output structure, unique IDs, valid references, navigation destinations and coverage of required user-facing journeys. Return validation errors for targeted correction under the shared retry limits. Escalate unresolved failures to the Orchestrator. Approval requires the combined scope and story review.

For example, a valid sign-in opens the specified destination. Invalid credentials keep the user on the form with an accessible error and a way to retry. If the destination is unspecified and affects product scope, report the gap. Runtime verification must later demonstrate each expected outcome on the current build.

Start with 20 hand-checked cases. Require complete expected page and journey coverage, valid navigation and interaction references, and zero unrequested features. Include revisions, keyboard use, phone browsers and failed actions. Score interaction correctness, visual consistency, accessibility and responsive behavior through human review. Record latency and token use alongside quality.

## V1 multipage frontend

Every v1 frontend uses vanilla HTML, CSS, and JavaScript. Derive a complete inventory of required pages and navigation paths from the approved user stories. Plan and generate every listed page with its own distinct HTML, CSS, and JavaScript files. Implement all page behavior and connect the pages so users can complete each journey from start to finish.

For example, a story might call for sign-up, sign-in, the main app, a home page, and an FAQ. Include these pages only when the approved stories require them.

Before acceptance, the Orchestrator checks the generated pages and navigation paths against the inventory and reviews runtime evidence from the latest code. The evidence must show that navigation and every interaction work across each complete story. Missing pages, placeholders, or incomplete flows block success even if sign-up works.

## User stories and feedback

V1 favors a lightweight user story and avoids full-screen previews.

Users can give feedback on the requirements and the UI/UX story independently. The Orchestrator routes each request to the responsible agent and presents revisions on the same screen for combined approval.

The Orchestrator routes requirement changes to the Requirements agent. The agent edits only the affected portions, preserves unrelated content, and never regenerates the full requirements document for a change.

For every revision, the Orchestrator assesses the impact internally, including effects on dependencies. Users approve product changes and any data loss. To save time and tokens, all agents revise only affected work and dependencies, preserving unrelated outputs. All mandatory checks still run on the latest code.

The Orchestrator reviews user feedback and chooses a response based on its impact. It makes small, local edits directly, assigns larger changes to the responsible specialists, or reopens planning when feedback changes the scope or dependencies. Every resulting code change must meet the same verification and acceptance criteria.

Minor feedback within the approved scope proceeds automatically only if it preserves existing user data. New features or changes to approved requirements need explicit user approval before implementation. The same verification rules apply in both cases.

## Architecture and planning

The Architecture agent maps each requirement’s end-to-end flow within the fixed stack.

The Architecture agent designs the full project architecture. It describes how each specialist should approach the work and what each must deliver. For every requirement, it traces the end-to-end flow, explains the design of the components involved, and identifies the technologies each component uses.

For example, a sign-in design traces form submission through the authentication API and account lookup to the success or error shown to the user. It describes the form, authentication service, and data store and names the technology used for each.

The Architecture agent returns the design to the Orchestrator for review. Before planning begins, every requirement must have acceptance criteria describing both success and failure outcomes.

The Orchestrator sends the validated Project Specification to the Planner. Together, they use the architecture to finalize shared components, APIs, routes, inputs, and outputs. The Planner breaks the design into tasks by specialist and returns them to the Orchestrator for review.

The current `ArchitectureSchema` covers the technology stack, system components, API contracts, database overview, deployment strategy, and security requirements. It lacks explicit fields for per-requirement flows and specialist deliverables.

The current `TaskSchema` records a file, symbols, and dependencies. It lacks explicit references to requirements and route contracts.

### Architecture agent design

The Orchestrator invokes one public Architecture node with approved requirements, UI/UX specifications, the fixed stack and relevant existing architecture and code. Limit tools to read-only access to relevant files, contracts and manifests. Prefer a modular monolith using FastAPI, SQLite and vanilla web pages. Avoid unnecessary infrastructure.

Design the system, detail each requirement flow, then validate consistency. Define the directory structure, modules, responsibilities and dependencies. Leave coding assignments to Planning. Propose entities, relationships, constraints and persistence rules for Database to implement. Propose API paths, methods, request and response shapes, permissions, validation and errors for finalization by Planning and the Orchestrator.

Trace each requirement ID through applicable pages, interaction IDs, API operations, business rules, data operations and observable outcomes. Address input validation and sensitive data exposure. Describe authentication and authorization only when required by the approved scope. Include a lightweight Mermaid system diagram and additional diagrams only for complex flows.

Python checks coverage, duplicate routes, unresolved dependencies, contract compatibility and references. An independent internal Architecture Reviewer checks the design against approved journeys and cross-component assumptions. Return product gaps through the Orchestrator to Requirements. Keep technical decisions internal. On revisions preserve unaffected design and report affected components, required changes, compatibility risks and downstream dependencies.

Evaluate on 20 checked cases for completeness, consistency, security, data relationships, simplicity, revision accuracy, latency and cost.

### Adaptive architecture design

The Architecture model derives feature groups from approved requirements, user journeys and shared dependencies. It can name new groups for unfamiliar capabilities. No fixed category list or default features. Sign-up and sign-in may form one group when requested. A single-user app without an account requirement gets no authentication flow. Python checks that groups reference valid requirements and that the design covers the full approved scope.

- For a small, cohesive app such as a calculator, use one design call followed by the independent review. Skip grouping and consolidation.
- For a complex app, establish the shared design and propose groups together. Design each group end to end against the shared contracts. Run at most three independent group calls concurrently. Respect dependencies. Consolidate proposals and resolve conflicts before accepting shared changes.
- On revisions, redesign only affected groups. Check dependencies when a shared contract changes. Preserve unaffected work and reassess the need for grouping as the app grows.

Benchmark single-call, existing layer-based and adaptive designs on the same 20 cases. Include a simple app, an unfamiliar feature, an app without accounts and a change affecting a shared contract. Compare coverage, invented features, conflicts, missed dependencies, corrections, latency and token cost.

Each group call uses the same architecture instructions and output contract. The global Architecture pass supplies group-specific instructions, relevant requirements, journeys, dependencies and shared contracts. Include only applicable layers.

### Architecture review strategy

During the initial design call, the global Architecture model chooses review depth from the approved behavior, dependencies and consequences of failure. It considers related requirements together, preserving their IDs. Counts of requirements, entities or groups do not select the strategy. Python validates the plan and checks that the selected reviews ran. The Orchestrator enforces budgets and reviews the result.

- Use one independent global review for a cohesive design, even if several groups contributed.
- Add focused reviews for selected high-risk features even in a small app. For complex designs requiring separate scrutiny across all groups, review each group before consolidation. The final global review checks cross-group compatibility and coverage of the approved scope.
- For revisions, review the affected design and dependent contracts. Expand scope when a shared change affects other groups.

The independent Architecture Reviewer returns findings with affected requirement IDs, feature group where applicable, problem, severity and recommended correction. Route corrections only to affected work and recheck impacted dependencies.

Evaluate equivalent approved behaviors described at different levels of detail. Include many simple items and a single high-risk operation to test whether the review strategy reflects consequences.

The global Architecture pass briefly explains its review strategy and why each selected feature needs independent review. The Architecture Reviewer may escalate once per architecture review to request additional focused scrutiny of an underestimated risk. Keep this cycle within the existing budget, recheck affected findings and report unresolved blockers to the Orchestrator.

## Project Specification before Planning

For each generated app, the Orchestrator uses Python to assemble one versioned Project Specification from validated agent outputs. No extra agent or model call rewrites them. The Orchestrator controls each invocation. The specification grows as results arrive.

1. Requirements supplies the user's problem, proposed solution, intended users, functional and non-functional requirements, stories, assumptions, scope, exclusions and observable success and failure criteria.
2. UI/UX adds the design system, page inventory, navigation, interaction IDs, expected states and outcomes. Keep these sections provisional until the user approves the scope and lightweight story together.
3. Architecture adds the reviewed system design, shared contracts, dependencies, constraints, specialist deliverables and feature designs. The user does not need a second technical approval.
4. Before invoking the Planner, validate that all required sections are present, current and consistent. Check IDs and links from approved requirements through interactions, design and verification expectations. Missing, stale or conflicting information blocks Planning. Return specific gaps to the owning agent through the Orchestrator, then revalidate.

### Contents and detail

Adapt To-Spec's problem, solution, user stories, implementation decisions, testing decisions, exclusions and relevant notes into a project overview and linked feature sections. Keep shared decisions at project level. For a single cohesive app, describe the feature inline without forcing decomposition.

Each feature section identifies applicable requirement IDs, user stories, scope and exclusions, acceptance criteria, page and interaction IDs, dependencies, implementation decisions and observable verification expectations. Include normal and failure paths. Record only supported decisions. Surface missing information instead of inventing behavior.

Include enough detail for task assignment. For persisted data, specify fields, types, constraints, defaults, relationships, indexes, operations and deletion behavior where relevant. For APIs, include methods, paths, request and response fields, errors, permissions and business rules. Connect UI actions to validation, state changes, recovery and expected results. Identify how to verify behavior through the running app. The Test agent still derives acceptance scenarios independently from approved requirements.

### Versions and access

Keep versioned source references, feature mappings and validation status in Project state. Preserve the source artifacts as authoritative. On revision, refresh only affected sections and dependent mappings, invalidate stale results and verify the assembled version before reuse. Give Planning the project overview and relevant feature details. Other specialists receive only relevant portions through the Orchestrator.

Support a readable Markdown export of a specific version for inspection, learning and documentation. The export is a snapshot. Editing it cannot change Project state or approval. Do not publish automatically.

## Adaptive planning

The Orchestrator calls one public Planner node and retains review, authorization, scheduling and execution tracking. The Planner manages its own planning calls. Python derives feature tickets from the validated Project Specification. A ticket references its feature section and specification version without copying the section. Reuse the feature groups defined by Architecture. A cohesive app with an inline feature can proceed directly to specialist assignments.

The Global Planner starts with a compact overview of features, shared contracts, components, dependencies, constraints and existing file ownership. It can retrieve detailed sections from the same specification version as needed. Architecture's complexity assessment informs the choice of strategy. The Global Planner judges the implementation workload independently. Many simple pages can require substantial coordination even when the architecture is simple.

- For simple work, generate all necessary specialist tickets in one model call.
- For complex work, agree shared interfaces, ownership and dependencies first. Give shared infrastructure its own tickets so multiple features can depend on the same work. Run independent feature planning calls in parallel. Each uses a common prompt with tailored instructions, the relevant feature section and applicable shared decisions. Assign only the specialists needed.
- Python consolidates and validates the tickets and dependencies. Send conflicts that require interpretation back to the Global Planner. Return the resulting plan to the Orchestrator for review before assignment.
- On revisions, replan affected features only. Revisit global planning when shared dependencies change and check affected consumers before resuming work.

Compare single-call and adaptive planning using the same independently checked evaluation cases. Include a small cohesive app, many pages with simple architecture, features sharing a file and a revision that affects a shared dependency.

### Specialist tickets

Keep tickets as structured records in Project state without requiring GitHub Issues or another external tracker. Each specialist ticket covers one logical unit of work for one owner. A single Frontend ticket can cover the HTML, CSS and JavaScript for a sign-in page.

Include the following information where applicable so the specialist can work without reading the full specification.

- Stable ticket ID, specification version, feature ID, requirement IDs and interaction IDs.
- Assigned specialist, objective, permitted files and permitted operations on each file.
- Dependencies by type, shared contracts, available imports, functions and classes.
- Required behavior, constraints, prohibited actions and expected deliverables.
- Acceptance criteria and instructions for verifying the result.

### Dependencies and ticket lifecycle

A contract dependency permits work to start once the interface is agreed. An execution dependency requires the upstream result to be available. For example, Frontend can build against an agreed sign-in API while Backend implements it. Integration needs the working endpoint.

Python checks references and dependencies. Block affected tickets on cycles, missing imports or unresolved references. Preserve the dependencies and report the conflict. An explicitly agreed pending export may support parallel design work, but integration must verify the actual export.

The Orchestrator uses Python rules to enforce ticket status transitions. The available statuses are Pending, Ready, In Progress, Submitted for Review, Changes Requested, Verified, Blocked and Cancelled. A feature ticket remains incomplete until every required specialist ticket is Verified and runtime checks demonstrate its acceptance criteria on the current build. Writing the files alone does not verify a ticket.

During replanning preserve unaffected ticket IDs, ownership, completed work and verification history. Retain earlier evidence for audit and invalidate it for acceptance wherever the change affects its conclusions. Recheck affected outcomes and enforce the project-wide runtime checks before acceptance.

### Planner tools, review and evaluation

Give the Planner read-only access to relevant source files, manifests, imports and exported symbols. Exclude web search, command execution and source modification. Start with Python validation and Orchestrator review. Consider a separate Planner Reviewer only if independent evaluation exposes recurring problems.

On validation failure, correct only the affected assignments and revalidate within the task and project retry budgets. Return unresolved problems and their affected tickets to the Orchestrator.

Use 20 manually verified cases for the planning comparison above. Measure requirement and interaction coverage, task clarity, dependency correctness, safe parallelism, ownership conflicts, unnecessary fragmentation, revision accuracy, latency and token cost.

## Plan review before coding

Before coding begins, the Orchestrator reviews the Planner’s output. It checks that the plan covers every requirement, describes each task clearly, identifies dependencies, and specifies which tasks can safely run in parallel.

If the Orchestrator finds issues, it sends feedback to both the Planner and the Architecture agent. They revise the plan and architecture as needed. The Orchestrator reviews the revisions again before affected coding begins.

## Agent context and coding briefs

The Planner defines tasks by specialist. After reviewing and approving those tasks, the Orchestrator uses the Planner’s output and its knowledge of the whole project to give each agent only the context needed to complete its assignment.

Before dispatch, the Orchestrator verifies existing import paths and functions against the actual project code. It explicitly labels dependencies that other agents are still building as **pending** in the coding brief.

Each coding brief specifies:

- Applicable requirements and expected deliverables.
- Routes the agent must implement and routes it must consume.
- Expected inputs and outputs for each route.
- Exact file and import paths.
- Available exported classes and functions and how to use each one.
- Required internal behavior and prohibited actions. For example, never expose passwords in responses or logs.

Coding agents must implement the agreed contracts and have limited discretion over local implementation details. They request missing context through the Orchestrator.

If an assignment is incomplete, the coding agent returns it to the Orchestrator. The Orchestrator resolves the gap and sends the corrected assignment back to the same coding agent.

See Orchestrator decisions 11 and 12 for local implementation freedom and edit boundaries.

## Shared coding framework

Use one abstract Python base class, CodingAgent, with three direct subclasses, DatabaseAgent, BackendAgent and FrontendAgent. The base implements the common ticket workflow. Each specialist inherits that workflow and customizes only what its role needs. Keep each specialist's entry point, prompts, model configuration, tools, validators and evaluation dataset in its own directory.

The Orchestrator dispatches a ticket to the concrete specialist. The shared run method validates ticket scope and version, loads relevant context, reads files, coordinates generation or targeted edits, applies controlled writes, runs checks and bounded repairs, then returns a structured result with evidence. Keep file permissions, dependency checks, retry and token budgets and common result validation outside overridable specialist behavior.

Use a small set of extension points for the specialist prompt and context, permitted tools, domain checks and role-specific result fields. Use inherited defaults where possible. For example, Database reports query exports and migration checks. Backend reports route coverage and transaction checks. Neither needs its own retry loop. Keep separate role-specific workflows out of the base class.

## Database ownership

The Orchestrator dispatches a specialist ticket prepared by the Planner to the Database agent. The agent implements the assigned persistence behavior in Python using SQLAlchemy with SQLite and returns its work to the Orchestrator for review.

Only the Database agent may change a generated app’s database schema.

The Database agent owns reusable database queries. The Backend agent uses those queries and owns business rules, authentication, and API routes.

For example, the Database agent provides the query that retrieves an account. The Backend agent decides whether to allow sign-in.

### Database agent execution

1. Use one coding agent with deterministic validation. Add an independent Database reviewer only if evaluation shows a recurring need.
2. Validate the assigned ticket and acceptance criteria before coding. Supply only relevant requirements, entity fields and types, constraints, relationships, indexes, query signatures and outcomes, relevant code and imports, permitted paths, prohibited edits, current schema and migration history.
3. Implement exactly the agreed contracts. Never invent tables, fields (including timestamps), relationships, indexes or operations. Return gaps or contradictions to the Orchestrator before making affected changes.
4. Use synchronous Python and SQLAlchemy 2.x with SQLite, Alembic migrations and pytest for the generated application.
5. Generate connection setup, session factory, model base and migration configuration from deterministic Python templates. Reserve model calls for project-specific code.
6. Under app/database/ use connection.py, base.py, models/ and queries/. Keep migrations in app/migrations/versions/. Generate only needed modules and group closely related models where useful.
7. Provide typed reusable queries specifying inputs, return values and failure behavior. Implement only required operations. Backend owns permission decisions and public responses.
8. Accept a caller-supplied session. Backend controls commit and rollback across a business operation. Queries never commit independently. For example, order creation and inventory deduction must succeed or roll back together.

### Schema changes and parallel work

9. For every existing schema change, add a versioned migration and rehearse it against representative synthetic records. Preserve data by default. Flag destructive changes and require explicit user approval before any data loss.
10. Allow parallel tickets only with independent files and compatible contracts. Serialize migration ordering to keep a consistent upgrade history.
11. Change only affected code. Preserve unrelated models and queries and leave applied migrations intact. Correct an applied migration through a new migration.

### Database checks, handoff and evaluation

12. Allow relevant source, schema and migration inspection, assigned file writes and controlled Docker checks against temporary data. Exclude real user data, unrestricted shell access and web search.
13. Require Python checks for syntax, imports, file scope, exact entity agreement, relationships, constraints, indexes, clean database creation, query signatures and behavior, foreign-key enforcement, transaction rollback and upgrades from the preceding schema with record preservation.
14. Run focused implementation checks locally in the isolated environment. The Test agent independently derives acceptance tests from approved requirements.
15. Return a Pydantic-validated result with ticket ID and version, created and modified files, implemented models, exported functions, migration details, validation evidence, unresolved dependencies, problems, status and recommended next action. The Orchestrator controls ticket status and final verification.
16. Repair implementation errors within existing limits. Return missing context and contract conflicts for clarification, flag destructive changes for approval and report infrastructure failures separately. A Docker outage blocks verification without consuming code repair attempts.
17. Evaluate independently on about 20 manually verified tickets covering simple and related entities, one-to-many and many-to-many relationships, uniqueness, indexes, queries, rollback, migrations with existing data, contradictory or incomplete instructions and unauthorized edits. Track correctness, contract compliance, data preservation, unnecessary edits, latency and tokens. Require zero destructive or unauthorized changes in the suite. Consider DSPy only after a reliable baseline.

## Backend agent

### Invocation and implementation

1. Use the shared coding framework above. Return the result to the Orchestrator, which owns ticket status and verification.
2. Start with one Backend coding agent, deterministic validation and independent testing. Consider a dedicated reviewer only if evaluation reveals recurring weaknesses.
3. Supply the assigned ticket, acceptance criteria, relevant requirements, business rules, all linked API contracts, request and response schemas, query signatures, entity definitions, authentication and permission rules, relevant files, imports, exports, permitted paths, prohibited changes and expected success and failure outcomes. Select by explicit contract references. Remove the current three-contract limit and keyword-based truncation.
4. Use FastAPI, Python, Pydantic v2, synchronous execution by default, Database-owned SQLAlchemy queries, pytest with FastAPI TestClient and Uvicorn.
5. Organize generated code under app/ with main.py, core/ for configuration and security, routers/, schemas/ and services/ for relevant features alongside Database-owned database/ and migrations/. Create only needed modules.
6. Routers handle HTTP, schemas validate input and output, services coordinate business logic and transactions, and core holds shared configuration and security. Keep simple endpoints lightweight.
7. Use deterministic Python templates for app initialization, router registration, configuration loading and frontend serving. Validate registration automatically.
8. Implement agreed methods, paths, parameters, bodies, status codes, errors and authentication exactly. Return incomplete or conflicting contracts to the Orchestrator.

### Business rules and security

9. Validate input, explicitly allow public response fields, restrict data operations and enforce resource ownership where applicable. Keep secrets out of source. Exclude sensitive values from logs and never expose passwords, hashes, secrets or internal exceptions in responses. Cover these rules in prompts, automated checks where feasible and independent runtime tests.
10. Only when required by approved scope, reuse a standard same-origin authentication implementation with cookie-based server-side sessions, established password hashing libraries, session expiry, logout and CSRF protection.
11. Enforce authorization on the server even if Frontend hides an action. Include negative cases such as one user requesting another user's private task.
12. Control commit and rollback across the complete business transaction using the shared session and Database queries. Roll back on failure.
13. Agree on a consistent public error shape with code, message and details, such as {"code":"TASK_NOT_FOUND","message":"The requested task could not be found.","details":{}}. Keep sanitized internal diagnostics separate.

### Dependencies, checks and handoff

14. Work in parallel against approved query contracts. Mark pending dependencies and wait for real implementations before verifying database behavior.
15. Request missing queries through the Orchestrator. Never duplicate query logic or change Database-owned files.
16. Own the FastAPI entry point and serve the vanilla frontend from the same local container. Register API routes before frontend serving. Verify that all approved pages remain reachable and API routes still resolve correctly.
17. Permit relevant file, contract and database export inspection, assigned writes, isolated API checks and sanitized runtime diagnostics. Exclude unrestricted shell access, web search and edits outside assigned scope.
18. Check syntax, imports, startup, duplicate and missing routes, generated OpenAPI against assigned contracts, request and response validation, successful and failing requests, applicable authentication and authorization, real database integration, rollback, sensitive data exposure and file ownership. Follow focused checks with independent Testing and Integration verification.
19. Return a Pydantic-validated result with ticket ID and version, created and modified files, implemented routes, exported functions and classes, business rules, query dependencies, evidence, unresolved problems, failure classification and recommended action. Repair local errors within shared limits. Escalate contract gaps to the Orchestrator.
20. Evaluate separately on about 20 manually checked tickets covering CRUD, related endpoints including more than three routes, validation, business rules, authentication, logout, permissions, invalid and malicious inputs, missing queries, transaction failures, revisions, conflicting contracts and sensitive data exposure. Measure contract compliance, correctness, security failures, regressions, unnecessary edits, latency and tokens. Require zero critical security violations and unauthorized edits in the suite. Consider DSPy only after establishing a baseline.

## Frontend agent

### Invocation and generation

1. The Orchestrator dispatches the ticket to FrontendAgent, a CodingAgent subclass. Start with one coding agent, focused browser checks and independent testing. No dedicated Frontend reviewer initially.
2. Supply assigned tickets, acceptance criteria, relevant requirements and stories, UI/UX specifications, page inventory, navigation relationships, interaction IDs and expected outcomes, relevant API contracts and errors, existing shared components and utilities, assigned files and available imports. Include every contract needed by the work and omit unrelated context.
3. Follow the approved design system. Choose semantic elements, CSS techniques and local JavaScript organization within that design. Return changes to behavior, navigation or design direction to the Orchestrator.
4. Under frontend/ use index.html with its own homepage CSS and JavaScript when applicable, assets/images/ and assets/icons/ for local media, shared/ for common styles.css, api.js, components.js and utilities.js, and pages/<page>/ for each additional page's HTML, CSS and JavaScript. Generate only required files and pages. Never assume login or multiple pages.
5. Generate one logical page and its related files together when feasible to keep selectors, element IDs and handlers aligned. Split large pages into focused calls only as needed.
6. Use reusable vanilla JavaScript components for repeated navigation, footers, dialogs or notifications where useful. Avoid building a custom framework.
7. Generate shared CSS variables deterministically from approved UI/UX tokens for colors, typography, spacing, radii and other shared values.

### Interaction behavior

8. Route backend calls through a shared API utility for requests, JSON parsing, session handling, standardized errors and network failures. Keep feature behavior in page modules.
9. Allow work in parallel against agreed API contracts. Restrict temporary fixtures to isolated tests. Verify against the actual backend and never ship mocks as functionality.
10. Map each approved interaction ID to its page, control, event, handler, API operation if any, expected success and failure outcomes, and evidence references when available. For example, completing a task updates its state on success and restores the checkbox with an error on failure. Report missing mappings explicitly.
11. Implement applicable initial, empty, loading, submitting, success, invalid input, backend error, network failure, expired session and recovery states. Prevent duplicate submissions and leave the UI consistent after failures.
12. Use the agreed session mechanism where needed, including CSRF handling, expiration and logout. Keep sensitive credentials out of browser storage. Render untrusted content safely. Backend enforces authorization.

### Presentation and tools

13. Verify every page at representative desktop, tablet and phone browser sizes. Check navigation, overflow, readability, forms and touch controls.
14. Require semantic HTML, keyboard operation, visible focus, meaningful labels, readable contrast, accessible errors and usable controls.
15. Capture runtime screenshots as evidence alongside browser layout checks. Consider selective vision-model review only if evaluations reveal recurring visual defects missed by automation.
16. Prefer local assets, approved icons, system fonts and native browser features. Report missing required assets. Avoid broken links, meaningless placeholders and unnecessary external dependencies.
17. Allow relevant file, design and contract inspection, assigned file writes and controlled Playwright checks in the isolated environment, including screenshots, console errors and network failures. Exclude backend edits, unrestricted shell and web search.

### Validation and handoff

18. Check required pages and files, valid HTML/CSS/JavaScript, imports, assets, navigation, controls, event handlers, API compliance, console errors, unexpected network failures, responsive layouts, accessibility, complete interaction coverage and unfinished placeholders. Independent Testing and Runtime verification establish final evidence beyond focused Frontend checks.
19. Return a Pydantic-validated result with ticket ID and version, created and modified files, page-to-file mapping, interaction IDs and mappings, navigation paths, API dependencies, shared components and exports, check results, screenshot references, missing behavior, unresolved dependencies, failure classification and recommended action. Use shared targeted repair and recovery rules.
20. Evaluate on about 20 manually verified cases across single-page and multipage apps, forms, validation, authentication, dashboards, CRUD, shared navigation, missing dependencies, network failures, responsive layouts, accessibility, revisions and incomplete journeys. Track functional coverage, design fidelity, interaction correctness, responsiveness, regressions, latency and tokens. Passing cases require complete mandatory interaction coverage and zero broken required navigation paths.

## Testing (Test agent)

### Independence and inputs

1. Keep Testing independent of CodingAgent. Testing defines expected behavior, Runtime executes checks and the Orchestrator decides acceptance.
2. The Orchestrator can invoke Testing once the Project Specification is validated, in parallel with Planning and coding.
3. Supply the original request, relevant answers, approved functional and non-functional requirements, stories, acceptance criteria, page inventory, interaction IDs, API contracts, business rules, success and failure outcomes and relevant previous scenarios. Exclude generated code and Planner tickets during initial design.
4. Use one generation call for simple apps. For complex apps, plan global coverage, generate focused scenarios using Architecture's dynamic feature groups and consolidate them. Independently check coverage against original requirements across groups.

### Scenarios and coverage

5. Produce Pydantic-validated records with stable IDs, names, requirement and applicable interaction IDs, type, prerequisites, ordered steps and assertions. Use a controlled vocabulary of actions and assertions for deterministic execution instead of arbitrary test scripts.
6. Cover applicable functional, negative, boundary, authorization, API, browser, persistence, end-to-end, regression and measurable non-functional requirements including accessibility and responsiveness.
7. Maintain a coverage matrix linking requirements, interactions and expected outcomes to scenarios. Python checks references and flags missing outcomes. Separate planned coverage from execution results. Missing mandatory coverage blocks acceptance.
8. Cover success for every requirement and each applicable failure condition. Derive checks from distinct behaviors without fixed quotas.
9. Include complete cross-feature journeys. For example, register, sign in, create and edit a task, sign out, sign in again and verify the saved changes.
10. Assert observable consequences. A success message alone cannot demonstrate persistence. Reload or retrieve the record and verify its contents.

### Review and protection

11. Keep the author and independent Test Reviewer inside one public Testing node. Review once after consolidation for missing requirements, interactions or failure cases, weak assertions, contradictions and tests that could pass with broken behavior. Allow one focused correction cycle before escalation.
12. Only Testing can propose changes to protected scenarios. Require independent review of every change against approved requirements. Coding agents may receive relevant expectations and failure evidence for repairs.
13. Report specification gaps to the Orchestrator. If a required deletion operation is missing, preserve the requirement and report the gap without inventing an endpoint.
14. Preserve invalid scenarios, validation errors and affected requirement IDs after exhausted corrections. Unresolved mandatory coverage blocks acceptance even if all executable tests pass.

### Execution boundary

15. Define synthetic data and prerequisites for independent, reproducible scenarios. Runtime prepares them in isolated Docker verification without real user data or reliance on earlier scenarios.
16. Runtime owns execution and reporting through pytest, HTTPX for API calls and Playwright for browsers in Docker. Python validators check scenario structure and coverage.
17. Reference approved interaction IDs and meaningful controls. Runtime resolves accessible roles, labels or stable identifiers. Avoid layout-dependent selectors.
18. Keep mandatory or advisory priority separate from execution status. Blocked or unexecuted mandatory checks prevent acceptance. Models cannot downgrade mandatory behavior.

### Revisions and reliability

19. Update affected scenarios only. Preserve unaffected IDs and earlier versions, recompute coverage and rerun mandatory checks on the latest build.
20. Add a lasting regression scenario for each confirmed defect missed by the suite. Reproduce the failure and verify the general expected behavior.
21. Record conflicting results on the same version and route them to triage. Preserve both outcomes and never retry until a pass hides the inconsistency.

### Tools, handoff and evaluation

22. Allow approved requirements, design and contract reads, prior scenario lookup, validation, coverage calculations and writes to owned scenarios. Provide sanitized execution evidence for focused repairs. Exclude generated code during initial design, application edits, web search and unrestricted shell access.
23. Return a Pydantic-validated result with suite ID, specification version, scenarios and IDs, coverage matrix, data definitions, assertions, priorities, missing coverage, contradictions, reviewer findings, invalid or blocked scenarios and recommended action. Report design completeness separately from runtime success.
24. Start with about 20 manually verified specification cases. Compare correct applications with deliberately defective variants through mutation testing. Examples include a no-op Save button, invalid password acceptance, fake deletion, lost data after refresh and missing pages. Measure requirement and interaction coverage, mutation detection, false positives on correct apps, missing negative cases, assertion quality, reviewer effectiveness, reproducibility, latency and tokens.

## Integration

1. Provide one read-only LangGraph node with independent deterministic Python validators for files, imports, exports, dependencies, API contracts, database, frontend and ticket coverage. No LLM calls, file regeneration, direct dispatch or repairs.
2. Compare actual generated files with the versioned Project Specification, architecture, approved plan, specialist tickets, code and file manifests, imports, exports, interaction mappings and declared dependencies. Never rely solely on reported completion.
3. Support targeted checks on a completed ticket and affected dependencies during coding. Require a full assembled application check before final Runtime verification. Allow unrelated coding work to continue during targeted checks.
4. Check required files, meaningful content, submitted deliverables, ownership, functions, classes, exports and detectable placeholders or stubs.
5. Parse Python with ast and JavaScript with a language-aware parser. Resolve module paths, symbols, signatures and statically knowable argument compatibility. Require runtime evidence for dynamic references.
6. Detect undeclared packages, missing modules, incompatible declared constraints, unresolved ticket dependencies, execution-breaking cycles and pending exports treated as available. Runtime confirms installation and import behavior.
7. Compare declared routes, methods, schemas, statuses, authorization declarations and registration against all agreed contracts. Report a missing POST /products against its Backend ticket. Runtime confirms live registration, OpenAPI and behavior.
8. Check models, tables, fields, types, relationships, constraints, indexes, query signatures, exports, migrations and Backend compatibility. Runtime proves actual persistence behavior.
9. Check approved pages, page files, assets, modules, navigation, interaction mappings, API calls, controls and handlers where source permits. Browser verification proves behavior.
10. Match producers with consumers across specialist boundaries. Different local variable names may be valid. Reject incompatible keywords or an incorrect route path.
11. Classify findings as error, warning, unverified or blocked. A mandatory condition that cannot be established statically requires runtime proof or remains unresolved.
12. Return structured findings with ID, validator, severity, ticket, owner, location, expected and observed facts and affected requirement IDs. The Orchestrator assigns corrections.
13. Collect independent findings in one pass. Group related consequences under their primary issue while retaining affected consumers.
14. Never allow a model to waive mandatory findings. Resolve false positives through corrected validators or deterministic evidence, including appropriate runtime checks.
15. Evaluate with unit tests and fixtures for valid projects, broken imports and exports, signatures, missing routes or registration, incorrect database fields, broken links, dependencies and incomplete tickets. Track detection, false positives and execution time without LLM evaluation.

**Hybrid validation.** Give Integration read-only access to one versioned generated app tree and its contracts. Index once per revision. Recheck the changed ticket, its providers and affected downstream consumers across features. Use file-level diagnostics and feature-level summaries. Fall back to full validation when impact is uncertain.

## Runtime verification

The Orchestrator invokes Runtime once for a verification run. Build the image from current deliverables, start the isolated app and initialize its temporary database once per invocation. Check readiness and health. Execute the Test agent's API and Playwright scenarios grouped by feature, including journeys across features. Never rebuild, restart the app or initialize the database between features or scenarios.

Preserve state within a journey. Return to a clean, safe starting state between independent scenarios without restarting infrastructure. A feature failure is recorded and does not end the run. Continue all independent checks that can safely run. Mark dependent or unsafe checks blocked with a reason if prerequisites fail. Accumulate the report before leaving the node.

Report the failed stage, affected features, observed reason, evidence and suggested destination to the Orchestrator. Distinguish confirmed facts from unknown causes. Docker unavailable is an infrastructure blocker without a code repair. A database initialization failure includes the observed error and a Database routing suggestion. The Orchestrator can return it to Database directly or obtain a revised ticket from Planner first. All results return through the Orchestrator.

On every exit, preserve evidence and clean up the run's temporary containers, networks, volumes and other owned resources before returning control to the Orchestrator. Leave the last working app untouched. After corrections, recheck Integration and start a fresh Runtime invocation for the revised build. Rerun all mandatory checks before acceptance.

### Runtime execution and isolation

Use a deterministic LangGraph node without LLM calls. Separate Docker and environment management, readiness, database checks, API and browser execution, coverage checks and evidence collection. Final verification requires a full Integration pass on mandatory structural checks, all application files, a validated suite with complete mandatory coverage and available Docker. Focused diagnostics cannot substitute for final verification.

Build once per invocation from delivered files and declared dependencies. Report missing packages without silently installing extras. Use an isolated network, temporary SQLite storage and bounded CPU, memory and execution time. Run test tooling separately from the delivered app. Keep host credentials, unrelated files and the Docker socket inaccessible to the generated app.

Initialize according to startup requirements. Check process stability, HTTP readiness, health response, database access, initialization and homepage loading. Run smoke checks, then sequential feature checks with API and browser scenarios, cross-feature journeys and final coverage reconciliation. Configure deadlines for builds, startup, HTTP requests, browser actions, scenarios and the entire run. Bound readiness polling and infrastructure retries. Never retry functional assertions until they pass.

Reuse the application, browser process and main database throughout the invocation. Give each independent scenario a fresh browser context, clean sessions and cookies, isolated synthetic records and targeted cleanup. Retain state across steps of a single journey. Run destructive and migration checks on separate temporary SQLite databases within the same verification environment without rebuilding Docker. Confirm schema creation, upgrades from prior versions, constraint enforcement, persistence, rollback and preservation of synthetic records.

### Live checks and evidence

Use HTTPX to compare live OpenAPI and registered routes with approved contracts. Verify methods, validation, responses, permissions, errors, side effects and persistence through subsequent requests. Use Playwright with Chromium for every applicable interaction, including navigation, forms, authentication, CRUD, dialogs, error and loading states, empty states and refresh persistence. Run complete journeys primarily at 1440 x 900. Check every page layout and critical responsive interactions at 768 x 1024 and 390 x 844, extending journeys wherever behavior differs. Defer other browser engines.

Check overflow, hidden or unreachable controls, overlap, broken images, labels, keyboard access, obvious contrast problems and unexpected console errors. Use automated accessibility checks such as axe-core and screenshots. Document limits of automated visual and accessibility checks. No mandatory vision-model review.

Record build and specification versions, scenario, requirement and interaction IDs, expected and observed outcomes, status, duration, sanitized logs, relevant requests and responses, browser console and network errors, page and failure screenshots and traces for failed journeys. Keep large artifacts separately with references in graph state. Remove sensitive values. Suggest likely owners from evidence, including Testing for invalid scenarios. Return ambiguous failures to the Orchestrator without guessing a cause.

Return PASSED or PASSED_WITH_WARNINGS only with a current full Integration pass, passing mandatory scenarios, complete interaction evidence, no skipped mandatory checks, no mandatory coverage gaps and no unresolved critical failures. FAILED indicates a confirmed mandatory failure. BLOCKED indicates incomplete verification. Neither permits acceptance.

Evaluate with deterministic reference apps covering failed startup, readiness timeout, incorrect API data, lost writes, inert controls, migration data loss, browser timeouts, Docker outages, skipped checks and stale evidence. Detect every seeded mandatory failure and reject false passes.

## V1 completion and deferred work

Defer a dedicated Triage and repair component. Keep the Orchestrator's existing feedback and bounded specialist correction rules. Send failures back to the Orchestrator even when ownership is unclear.

A deterministic Python script writes only a README explaining how to run the generated app in local Docker. Replace the existing model-written introduction and host setup steps. No separate Docs agent.

The Orchestrator owns the terminal decision and routes directly to LangGraph END. No separate Finalization node. Ending a run does not imply acceptance. Apply the existing success criteria and preserve the last working version when verification is blocked or fails.

## Parallel work

Python enforces file scope for every agent, including the Orchestrator. It blocks attempts to create or modify any unassigned file until the Orchestrator explicitly grants permission and updates the assignment’s file scope.

Only one writer may edit a file at a time. Other agents request changes through the Orchestrator. Scope changes and small direct fixes must respect this rule.

Parallel work is optional. Before dispatching dependent tasks in parallel, the Orchestrator confirms that the specialists agree on the interfaces their work shares.

If a shared interface changes during a build, the Orchestrator pauses only the affected agents. They update the shared agreement and recheck affected work against it before resuming. Other agents continue working.

## Direct edits

The Orchestrator may make only small, local fixes directly. It sends larger changes or changes spanning multiple agents back to the responsible specialists with feedback.

## Recovery

Classify infrastructure failures separately from code failures before starting repairs. If Docker is unavailable, report plainly that Docker is unavailable and verification is blocked. Do not rewrite code, start a code repair, or count the outage against code repair attempts.

Python enforces token and retry limits at both project and task levels. See Orchestrator decisions 24 and 25 for configurable starting limits. All recovery steps must stay within both budgets.

1. The original specialist gets at most two repair attempts per issue within the remaining project and task budgets. The Orchestrator compares each failure with the issue’s attempt history.
2. If a failure recurs, the Orchestrator escalates immediately for independent diagnosis by a different specialist with relevant expertise. It skips any remaining attempt that would repeat the failed approach. If two attempts fail, independent diagnosis is mandatory.
3. The Orchestrator then revisits the plan or architecture and directs the responsible specialists to rebuild the affected component.

If any applicable limit prevents further recovery, the Orchestrator preserves working progress and explains the remaining limitation in plain language without claiming success.

Nontechnical users make only business or product decisions. The Orchestrator never asks them to debug.

## Grill with Docs interview checklist

The foundation reviews are complete. Revisit the two deferred topics separately. Start by reading this plan and [the glossary](GLOSSARY.md). Preserve approved decisions. The interview prompts below suggest possible inputs, internal work, and outputs for discussion. They do not settle new design choices.

### Session guide

1. Trace the current behavior through the graph, relevant code, schemas, and tests. Identify gaps against the approved design. For a new role, locate where its responsibilities currently fall.
2. Batch independent high-impact questions in each round. Recommend an answer, explain the trade-off, and wait for the user before moving to dependent decisions.
3. Establish the invocation trigger, required and optional inputs, internal architecture and steps, outputs, validation, error handling, retries, and handoff. Walk through a successful case and a failure. Check who owns recovery and what evidence the Orchestrator receives.
4. Record accepted decisions in the relevant sections of this plan. Keep remaining questions with their topic. Update canonical terms in GLOSSARY.md only when settled.
5. If interrupted, leave the box unchecked and note the next question beside it. Check the box after the user confirms the review is complete. Give any newly identified subagent its own interview entry.

The foundation specification consolidates the approved decisions. Future reviews can extend it after separate approval.

### Deferred persistence and memory interview

- **Persistent storage and memory.** Trace a build through interruption and recovery across the graph, Orchestrator, and every specialist below, including Requirements and each coding agent. Consider project state, file versions, prior decisions, and reviewed results as inputs. Decide what each participant reads, retains, updates, or invalidates. Define how checkpoints reference snapshots, how recovery selects the latest valid checkpoint, and what restored context and progress return to the Orchestrator. Storage and memory mechanisms remain open.

### Separate role interviews

Each entry starts with possible inputs, then describes work after invocation and a return to the Orchestrator. For the Orchestrator itself, discuss what it passes to LangGraph and the user.

- **Orchestrator.** Use project state, approvals, and specialist results to assess impact, prepare briefs, and review evidence. Identify which decisions require judgment and which Python routes predictably. Review project and task token and retry limits and local editing boundaries.
- **Requirements.** Use the request, existing scope, and feedback to identify meaningful product questions and revise affected requirements. Return plain-language features, assumptions, flows, and outstanding choices.
- **UI/UX.** Use requirements and design feedback to trace user journeys and identify pages and navigation. Return a lightweight story and proposed page inventory for combined review.
- **Architecture.** Use approved scope, story, and fixed stack to map end-to-end flows and component boundaries. Return the design, interfaces, specialist deliverables, and gaps in success or failure criteria.
- **Planner.** Use the validated Project Specification to agree on contracts with the Orchestrator and decompose work. Return assignments, file ownership, dependencies, and opportunities for safe parallel work.
- **Database.** Use the assigned ticket, entity definitions, query contracts and schema history to implement persistence and test with synthetic data. Return changed files, exported query interfaces, and any data-loss risks requiring approval.
- **Backend.** Use route contracts and query interfaces to implement authentication, business rules, and API behavior. Return changed files, route coverage, and unresolved dependencies.
- **Frontend.** Use the story, page inventory, and API contracts to connect page-specific files, navigation, and interactions. Return a page-to-file mapping, connected journeys, and gaps.
- **Testing (Test agent).** Derive success and failure scenarios independently from approved requirements. Return scenarios and coverage gaps to the Orchestrator, including requirements missing from the plan.
- **Integration.** Review deterministic checks across tickets, contracts and generated files, and reporting to the Orchestrator.
- **Runtime verification.** Use the current build, page inventory, and stories to run isolated smoke checks and full journeys. Return observed outcomes and missing evidence per interaction. Decide how to establish complete coverage.
- **Triage and repair.** Dedicated component deferred. The Orchestrator routes specialist corrections.
- **Documentation.** Generate local Docker run instructions with a Python README script.
- **Finalization.** The Orchestrator routes directly to END.

### 15 follow-up sessions

- [ ] Persistent storage and memory (deferred beyond the foundation)
- [x] Orchestrator
- [x] Requirements
- [x] UI/UX
- [x] Architecture
- [x] Planner
- [x] Database
- [x] Backend
- [x] Frontend
- [x] Testing (Test agent)
- [x] Integration
- [x] Runtime verification
- [ ] Triage and repair (deferred beyond v1)
- [x] Documentation (Python README script)
- [x] Finalization (Orchestrator to END)
