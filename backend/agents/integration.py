"""
Integration Agent — static checks + bounded LLM repair loop.

First, every planned file that was never written (in the Code Manifest, no
Planned Content, absent from generated_code) is regenerated with its owning
agent's coding prompt through the coding loop's single-file path — at most
MAX_REGENERATE_ATTEMPTS attempts per file, each counted in `rounds`, the retry
carrying the last Write refusal reason. A file still missing afterwards is a
`missing_file` error naming the file and its owner (or saying no coding
profile exists for the owner). It is never sent to repair, and neither is any
import finding naming it, so repair never drops the dependency; its importers'
other errors are repaired as usual.

Then it collects every file the coding agents wrote (generated_code buckets), runs the
checker seam (core.static_checks.run_all_checks) over them, and repairs:

  - error findings are grouped by owning agent through the Code Manifest,
    then by file (one repair call handles one file)
  - each failing file is sent to the LLM in a repair prompt holding the file
    content, all its findings with line numbers, and the relevant contract
    excerpt (API contract for HTTP issues, Code Manifest field contract for
    schema issues)
  - each finding is shown with its evidence (what the checker saw, e.g. the
    frontend calls it read), so a misread is visible to the repair step
  - the repair reply may declare a numbered finding a false positive, with a
    reason and evidence: code quoted from the file as sent that shows the
    checker is wrong. The quote must pass the dismissal evidence rule
    (core.static_checks.dismissal): present in the file, and for checks with
    their own rule (frontend coverage) showing what the finding asks for. An
    accepted finding is Dismissed (kept with its reason and evidence in
    static_checks.dismissed), never counted as repaired, and a reply that only
    dismisses leaves the file unchanged; a rejected declaration is logged and
    its finding stays open. A whole-file `false_positive: true` quotes no
    evidence, so it dismisses nothing
  - the repair prompt bans the workarounds that clear a checker without
    fixing the cause: guessing method names, building identifiers at runtime,
    and catching broad exceptions to hide a mismatch
  - the repaired file is written through the existing safe-write guard,
    replaces its bucket entry, and is re-checked on its own
  - maximum MAX_REPAIR_ROUNDS rounds per file — a failed attempt (LLM error,
    unusable reply, refused write) consumes a round but the file keeps its
    remaining allowance; warning findings never trigger repair; files that
    survive every round are logged to the state error list with
    file/line/message

Outcome (state.static_checks):

  - verdict  → pass (no errors, or every error Dismissed) / repaired (every
    failing file healed or its findings Dismissed) / failed
  - findings → the final checker findings (repaired files' errors and
    Dismissed findings dropped)
  - rounds   → total repair rounds performed
  - repaired_files → rewritten files that ended their rounds with zero error findings
  - dismissed → the Dismissed findings, each with its reason

Repair LLM calls go through the shared _call_with_system helper, so their
tokens/call counts land in the same state metrics as every other agent.

Follows the base-agent contract: accepts the full state (dict or ProjectState),
returns only the changed fields as a diff dict.
"""
import logging
import os
from collections import Counter
from typing import Any, Callable, NamedTuple

from backend.agents.base import BaseAgent
from backend.agents.coding_loop import (
    CodingAgent,
    CodingProfile,
    build_import_contract,
    filter_api_contracts_by_relevance,
    refusal_recorder,
)
from backend.core.state import (
    DismissedFinding,
    FindingSeverity,
    ProjectState,
    StaticChecks,
    StaticFinding,
    StaticVerdict,
    backend_persistence_rules,
    owner_layer,
    render_persistence_contract,
)
from backend.core.runtime.repair import SYNTAX_CHECKS, RepairResult
from backend.core.static_checks import run_all_checks
from backend.core.static_checks.dismissal import dismissal_problem
from backend.core.static_checks.persistence_checker import PERSISTENCE_CHECKS
from backend.core.workspace import dotted_import

logger = logging.getLogger(__name__)


def _profile_for(owner: str) -> CodingProfile | None:
    """The CodingProfile of an owning agent key (aliases included); None when it has none.
    The profiles are imported lazily: the agents import the coding loop."""
    from backend.agents.backend import BACKEND_PROFILE
    from backend.agents.data_base import DATABASE_PROFILE
    from backend.agents.frontend import FRONTEND_PROFILE

    profiles = {
        "backend": BACKEND_PROFILE,
        "frontend": FRONTEND_PROFILE,
        "database": DATABASE_PROFILE,
    }
    return profiles.get(owner_layer(owner) or "")


def _imports_missing_module(finding: StaticFinding, missing_modules: set[str]) -> bool:
    """True for an import finding whose target is (inside) a still-missing module."""
    if finding.check != "python_imports" or not missing_modules:
        return False
    return any(
        f"'{module}'" in finding.message or f"'{module}." in finding.message
        for module in missing_modules
    )


class Recovery(NamedTuple):
    """Outcome of regenerating the never-written planned files."""
    rounds: int                    # regeneration attempts made
    regenerated: list[str]         # files written by a regeneration
    still_missing: dict[str, str]  # file -> owner, never written


class RepairOutcome(NamedTuple):
    """Outcome of the repair loop."""
    rounds: int                                   # repair rounds performed
    repaired: list[str]                           # rewritten files left with no error finding
    survivors: dict[str, list[StaticFinding]]     # file -> its remaining error findings
    dismissed: list[DismissedFinding]             # findings declared false positives
    rewritten: set[str]                           # files whose code a repair rewrote


class RepairRound(NamedTuple):
    """Outcome of one repair attempt on one file."""
    remaining: list[StaticFinding]                # the file's error findings still open
    rewritten: bool                               # the reply's code was written


def _finding_key(finding: StaticFinding) -> tuple[str, str, str]:
    """A finding's identity across a rewrite of its file: its line may shift."""
    return (finding.file, finding.check, finding.message)


def _match_key(finding: StaticFinding, rewritten: set[str]) -> tuple:
    """A finding's identity for matching dismissals.

    While its file is unchanged the line is part of the identity, so a
    dismissal never covers a look-alike on another line. Once the file was
    rewritten lines shift, so the line is dropped.
    """
    if finding.file in rewritten:
        return _finding_key(finding)
    return (*_finding_key(finding), finding.line)


def _undismissed(
    findings: list[StaticFinding],
    dismissed: list[DismissedFinding],
    rewritten: set[str],
) -> list[StaticFinding]:
    """*findings* minus the error findings *dismissed* covers.

    Each dismissal covers at most one finding, so a rewritten file never has
    more findings dismissed than were declared false positives.
    """
    budget = Counter(_match_key(d.finding, rewritten) for d in dismissed)
    kept: list[StaticFinding] = []
    for f in findings:
        key = _match_key(f, rewritten)
        if f.severity == FindingSeverity.ERROR and budget[key] > 0:
            budget[key] -= 1
        else:
            kept.append(f)
    return kept


def _still_reported(
    dismissals: list[DismissedFinding], findings: list[StaticFinding]
) -> list[DismissedFinding]:
    """The *dismissals* whose finding a re-check of the rewritten file still reports."""
    available = Counter(_finding_key(f) for f in findings)
    kept: list[DismissedFinding] = []
    for d in dismissals:
        key = _finding_key(d.finding)
        if available[key] > 0:
            available[key] -= 1
            kept.append(d)
    return kept


def _false_positives(
    data: dict, file_errors: list[StaticFinding], content: str
) -> list[DismissedFinding]:
    """The findings a repair reply declares false positives and backs with evidence.

    Shape: `"false_positives": [{"finding": <1-based number>, "reason": "...",
    "evidence": "<code quoted from the file>"}]`. A declaration is accepted only
    with a non-empty reason and evidence that passes the dismissal evidence rule
    (core.static_checks.dismissal) against *content*, the file as it was sent
    for repair. A rejected declaration is logged and its finding stays open. The
    older whole-file form (`"false_positive": true`) carries no evidence for
    any finding, so it dismisses nothing.
    """
    filepath = file_errors[0].file if file_errors else ""
    if data.get("false_positive") is True:
        logger.warning(
            "[IntegrationAgent] %s: whole-file false_positive rejected: a dismissal "
            "must name each finding and quote its evidence", filepath,
        )
    dismissed: list[DismissedFinding] = []
    seen: set[int] = set()
    entries = data.get("false_positives")
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict):
            continue
        reason = str(entry.get("reason", "") or "").strip()
        try:
            index = int(entry.get("finding")) - 1
        except (TypeError, ValueError):
            continue
        if not reason or not 0 <= index < len(file_errors) or index in seen:
            continue
        finding = file_errors[index]
        evidence = str(entry.get("evidence", "") or "").strip()
        problem = dismissal_problem(finding, evidence, content)
        if problem:
            logger.warning(
                "[IntegrationAgent] %s: dismissal of [%s] finding %d rejected: %s",
                filepath, finding.check, index + 1, problem,
            )
            continue
        seen.add(index)
        dismissed.append(DismissedFinding(finding=finding, reason=reason, evidence=evidence))
    return dismissed


#: Maximum repair rounds per file. An unrepairable file stops after this many.
MAX_REPAIR_ROUNDS = 2
#: Maximum regeneration attempts per missing planned file, each counted as a round.
MAX_REGENERATE_ATTEMPTS = 2

#: The finding check a Runtime verification failure is repaired under.
RUNTIME_CHECK = "runtime"

#: Checks whose repair prompt gets the API contract excerpt (HTTP surface issues).
_HTTP_CHECKS = {"js_urls", "backend_routes", RUNTIME_CHECK}
_SCHEMA_CHECKS = {"sql_tables", "sql_columns"}

#: Workarounds the repair step must never use to clear a finding.
_REPAIR_BANS = (
    "Never guess method or attribute names (no trying several names, no "
    "getattr/hasattr probing, no retrying on TypeError or AttributeError): call "
    "the names the contracts and the imported code define.",
    "Never build identifiers, method names or keywords at runtime "
    "(e.g. \"upd\" + \"ate\"), and never reword docstrings or comments, just to get "
    "past a check.",
    "Never catch a broad exception (bare except, except Exception) to hide a "
    "mismatch or a failure: fix its cause.",
)

#: The repair reply's JSON shape.
_REPAIR_REPLY_FORMAT = (
    '{"filepath": "<path>", "code": "<full corrected file>", '
    '"false_positives": [{"finding": <finding number>, "reason": "<why the finding is wrong>", '
    '"evidence": "<code copied exactly from the file that shows it>"}]}'
)

#: How a false positive must be declared; shared by the system and user prompts.
_DISMISSAL_RULE = (
    "A static checker can be wrong. When a finding is a false positive (the code is "
    "right and the checker misread it), declare it in false_positives instead of "
    "changing the code to satisfy the checker, with a reason and, in \"evidence\", "
    "the code that proves it copied exactly from the current file content (it may "
    "span lines; for a missing call, quote the call). A declaration without "
    "evidence, or whose evidence is not in the file or does not show what the "
    "finding asks for, is rejected and the finding stays open."
)

_REPAIR_SYSTEM_PROMPT = (
    "You are the Integration Agent's code repair step. You receive ONE generated "
    "file, the numbered static-check findings against it, and the relevant contracts. "
    "Fix every real finding at its cause while changing as little as possible. "
    + _DISMISSAL_RULE + " " + " ".join(_REPAIR_BANS) + " "
    f"Reply with a single JSON object: {_REPAIR_REPLY_FORMAT}. Omit \"code\" when "
    "every finding is a false positive; the file is then left unchanged."
)


class IntegrationAgent(BaseAgent):
    """Static-check agent: verifies generated code and repairs error findings via the LLM."""

    @property
    def system_prompt(self) -> str:
        return (
            "You are the Integration Agent. You verify generated code statically "
            "and perform bounded, finding-driven repairs."
        )

    def _work(self, ps: ProjectState) -> None:
        # Planned files that were never written are regenerated first, with
        # their owner's coding prompt; the checks then see the recovered files.
        recovery = self._regenerate_missing(ps)
        still_missing = recovery.still_missing
        rounds = recovery.rounds
        files = ps.generated_code.all_files()
        missing_findings = [
            self._missing_finding(ps, filepath, owner)
            for filepath, owner in still_missing.items()
        ]
        # Never send a missing file's import finding to repair: the repair could
        # drop the dependency instead of the file being written. Its importers'
        # other errors are still repaired.
        missing_modules = {dotted_import(p) for p in still_missing if p.endswith(".py")}

        def unrepairable(f: StaticFinding) -> bool:
            return f.file in still_missing or _imports_missing_module(f, missing_modules)

        try:
            findings = run_all_checks(files, ps.code_manifest, ps.architecture)
        except Exception as exc:
            logger.exception("[IntegrationAgent] static checks crashed")
            findings = [StaticFinding(
                check="static_checks",
                severity=FindingSeverity.ERROR,
                message=f"Static checks failed: {exc}",
            )]

        errors = [
            f for f in findings
            if f.severity == FindingSeverity.ERROR and not unrepairable(f)
        ]
        verdict = StaticVerdict.REPAIRED if recovery.regenerated else StaticVerdict.PASS
        repaired_files: list[str] = list(recovery.regenerated)
        dismissed: list[DismissedFinding] = []
        final_findings = findings

        if errors:
            logger.info(
                "[IntegrationAgent] %d error finding(s) — starting repair loop",
                len(errors),
            )
            outcome = self._repair_loop(ps, files, errors, unrepairable)
            rounds += outcome.rounds
            repaired_files += outcome.repaired
            dismissed = outcome.dismissed
            # Individual rounds re-check only the repaired file's findings while
            # retaining the full project as dependency/schema context. After all
            # sequential repairs, this authoritative project check refreshes
            # cross-file errors and warnings before deriving the final verdict.
            try:
                final_findings = run_all_checks(
                    files, ps.code_manifest, ps.architecture
                )
            except Exception as exc:
                logger.exception("[IntegrationAgent] final static checks crashed")
                final_findings = [
                    finding
                    for file_findings in outcome.survivors.values()
                    for finding in file_findings
                ]
                final_findings.append(StaticFinding(
                    check="static_checks",
                    severity=FindingSeverity.ERROR,
                    message=f"Final static checks failed: {exc}",
                ))
            # A dismissed finding is a false positive, not an open error.
            final_findings = _undismissed(final_findings, dismissed, outcome.rewritten)

            final_error_files = {
                f.file
                for f in final_findings
                if f.severity == FindingSeverity.ERROR and f.file
            }
            repaired_files = [
                filepath
                for filepath in repaired_files
                if filepath not in final_error_files
            ]

            if any(f.severity == FindingSeverity.ERROR for f in final_findings):
                verdict = StaticVerdict.FAILED
            elif repaired_files or _undismissed(errors, dismissed, outcome.rewritten):
                verdict = StaticVerdict.REPAIRED
            else:
                verdict = StaticVerdict.PASS        # every error was a false positive

        final_findings = final_findings + missing_findings
        if any(f.severity == FindingSeverity.ERROR for f in final_findings):
            verdict = StaticVerdict.FAILED

        survivors = [
            f for f in final_findings if f.severity == FindingSeverity.ERROR
        ]
        warns = [
            f for f in final_findings if f.severity == FindingSeverity.WARN
        ]

        # A file regenerated and then repaired is still one repaired file.
        repaired_files = list(dict.fromkeys(repaired_files))
        ps.static_checks = StaticChecks(
            verdict=verdict,
            findings=final_findings,
            rounds=rounds,
            repaired_files=repaired_files,
            dismissed=dismissed,
        )

        for f in survivors:
            location = f"{f.file}:{f.line}" if f.line else f.file
            ps.log_error(self.name, f"{f.check}: {location} {f.message}".strip())

        logger.info(
            "[IntegrationAgent] verdict=%s errors=%d warnings=%d rounds=%d repaired=%d files=%d",
            ps.static_checks.verdict.value,
            len(survivors),
            len(warns),
            rounds,
            len(repaired_files),
            len(files),
        )

    # ── Missing-file recovery ──────────────────────────────────────────

    def _regenerate_missing(self, ps: ProjectState) -> Recovery:
        """Regenerate every missing planned file with its owner's coding prompt.

        A file is missing when the Code Manifest plans it, it has no Planned
        Content, and no generated-code bucket holds it. Each gets up to
        MAX_REGENERATE_ATTEMPTS attempts, each counted as a round.
        """
        files = ps.generated_code.all_files()
        missing = [
            fm for fm in ps.code_manifest.files.values()
            if fm.planned_content is None and fm.filepath not in files
        ]
        rounds = 0
        regenerated: list[str] = []
        still_missing: dict[str, str] = {}
        for fm in missing:
            owner = ps.code_manifest.owner_of(fm.filepath) or "unowned"
            profile = _profile_for(owner)
            written = False
            for attempt in range(1, MAX_REGENERATE_ATTEMPTS + 1):
                if profile is None:
                    break
                rounds += 1
                logger.info(
                    "[IntegrationAgent] regenerating missing %s (owner %s), attempt %d/%d",
                    fm.filepath, owner, attempt, MAX_REGENERATE_ATTEMPTS,
                )
                try:
                    written = CodingAgent.sharing(self, profile).regenerate(ps, fm.filepath)
                except Exception as exc:
                    logger.error("[IntegrationAgent] regenerating %s failed: %s", fm.filepath, exc)
                if written:
                    break
            if written:
                regenerated.append(fm.filepath)
            else:
                still_missing[fm.filepath] = owner
        return Recovery(rounds, regenerated, still_missing)

    @staticmethod
    def _missing_finding(ps: ProjectState, filepath: str, owner: str) -> StaticFinding:
        """The `missing_file` error for a planned file still unwritten after recovery."""
        if _profile_for(owner) is None:
            message = (
                f"Planned file '{filepath}' (owner: {owner}) was never written, and no "
                f"coding profile exists for owner '{owner}' to regenerate it"
            )
        else:
            message = (
                f"Planned file '{filepath}' (owner: {owner}) was never written after "
                f"{MAX_REGENERATE_ATTEMPTS} attempt(s)"
            )
        if filepath in ps.write_refusals:
            message += f" — last refusal: {ps.write_refusals[filepath]}"
        return StaticFinding(
            file=filepath, check="missing_file", severity=FindingSeverity.ERROR, message=message,
        )

    # ── Repair loop ────────────────────────────────────────────────────

    def _repair_loop(
        self,
        ps: ProjectState,
        files: dict[str, str],
        errors: list[StaticFinding],
        unrepairable: Callable[[StaticFinding], bool] = lambda f: False,
    ) -> RepairOutcome:
        """Repair error findings file by file, bounded rounds per file.

        Findings without a file (e.g. checker crashes) cannot be repaired and
        always count as survivors. A re-check's *unrepairable* findings are
        not kept against the file. A finding the reply declares a false
        positive is dismissed, not repaired: a file counts as repaired only
        when its code was rewritten.
        """
        by_owner: dict[str, dict[str, list[StaticFinding]]] = {}
        for f in errors:
            if f.file:
                owner = ps.code_manifest.owner_of(f.file) or "unowned"
                by_owner.setdefault(owner, {}).setdefault(f.file, []).append(f)

        rounds = 0
        repaired: list[str] = []
        survivors: dict[str, list[StaticFinding]] = {}
        dismissed: list[DismissedFinding] = []
        rewritten_files: set[str] = set()
        for finding in errors:
            if not finding.file:
                survivors.setdefault("", []).append(finding)
        refuse = refusal_recorder(ps)

        for owner, owned_files in by_owner.items():
            logger.info(
                "[IntegrationAgent] repairing %d file(s) owned by %s",
                len(owned_files),
                owner,
            )
            for filepath, file_errors in owned_files.items():
                rewritten = False
                for _ in range(MAX_REPAIR_ROUNDS):
                    rounds += 1
                    attempt = self._repair_round(
                        ps, files, filepath, file_errors, refuse, dismissed, rewritten_files
                    )
                    rewritten = rewritten or attempt.rewritten
                    file_errors = [f for f in attempt.remaining if not unrepairable(f)]
                    if not file_errors:
                        if rewritten:
                            repaired.append(filepath)
                        break
                if file_errors:
                    survivors[filepath] = file_errors

        return RepairOutcome(rounds, repaired, survivors, dismissed, rewritten_files)

    def _repair_round(
        self,
        ps: ProjectState,
        files: dict[str, str],
        filepath: str,
        file_errors: list[StaticFinding],
        refuse: Callable[[str, dict], None],
        dismissed: list[DismissedFinding],
        rewritten: set[str],
    ) -> RepairRound:
        """One repair attempt for *filepath*: prompt → LLM → dismiss false
        positives → safe-write → re-check.

        Findings the reply declares false positives (with a reason) are added
        to *dismissed* and leave the file's open findings; a reply that only
        dismisses changes no code. When the reply also rewrites the code, a
        dismissal is kept only if the re-check still reports its finding.
        *rewritten* collects the files whose code a repair wrote. A failed attempt (LLM error, unusable reply,
        refused write) returns the file's other findings unchanged: the attempt
        consumed a round, and the file keeps its remaining allowance.
        """
        prompt = self._build_repair_prompt(
            filepath, files.get(filepath, ""), file_errors, ps.code_manifest, ps.architecture
        )
        try:
            raw = self._call_with_system(
                _REPAIR_SYSTEM_PROMPT,
                prompt,
                agent_name="integration-repair",
                state=ps,
            )
        except Exception as exc:
            logger.error("[IntegrationAgent] repair LLM call failed for %s: %s", filepath, exc)
            return RepairRound(file_errors, False)

        try:
            data = self.extract_json(raw)
        except Exception as exc:
            logger.error("[IntegrationAgent] repair reply not JSON for %s: %s", filepath, exc)
            return RepairRound(file_errors, False)
        if not isinstance(data, dict):
            logger.error("[IntegrationAgent] repair reply for %s is not a JSON object", filepath)
            return RepairRound(file_errors, False)

        declared = _false_positives(data, file_errors, files.get(filepath, ""))

        def record(dismissals: list[DismissedFinding]) -> None:
            for dismissal in dismissals:
                logger.info(
                    "[IntegrationAgent] %s: [%s] dismissed as a false positive: %s",
                    filepath, dismissal.finding.check, dismissal.reason,
                )
                dismissed.append(dismissal)

        def unchanged() -> RepairRound:
            # The code was not rewritten, so the dismissals stand as declared.
            record(declared)
            return RepairRound(_undismissed(file_errors, dismissed, rewritten), False)

        code = str(data.get("code", "") or "").strip()
        if not code:
            attempt = unchanged()
            if attempt.remaining:
                logger.warning("[IntegrationAgent] repair reply for %s has no code", filepath)
            return attempt

        try:
            written = self.workspace.write(filepath, code, on_corrupt=refuse)
        except Exception as exc:
            logger.error("[IntegrationAgent] repair write failed for %s: %s", filepath, exc)
            return unchanged()
        if written is None:
            logger.warning("[IntegrationAgent] repair write refused (corrupt) for %s", filepath)
            return unchanged()

        ps.record_repaired(filepath, written)
        files[filepath] = written
        rewritten.add(filepath)

        try:
            rechecked = run_all_checks(files, ps.code_manifest, ps.architecture)
        except Exception as exc:
            logger.error("[IntegrationAgent] re-check crashed for %s: %s", filepath, exc)
            # The rewrite cannot be verified: keep the pre-repair findings as
            # survivors and drop the dismissals declared against the old code.
            return RepairRound(_undismissed(file_errors, dismissed, rewritten), True)
        file_rechecked = [
            f for f in rechecked
            if f.file == filepath and f.severity == FindingSeverity.ERROR
        ]
        record(_still_reported(declared, file_rechecked))
        return RepairRound(_undismissed(file_rechecked, dismissed, rewritten), True)

    # ── Runtime repair ─────────────────────────────────────────────────

    def repair_runtime_failure(self, ps: ProjectState, filepath: str, problem: str) -> RepairResult:
        """Repair *filepath* for a Runtime verification failure through the repair-by-owner path.

        *problem* (the failure records and triage's reasons) becomes one `runtime`
        error finding on the file. The repair loop rewrites the file, re-runs the
        static checks and repairs the static errors the rewrite left, within the
        file's MAX_REPAIR_ROUNDS. The result says whether the code was rewritten
        and which static errors survived (a surviving syntax error means the
        rewrite is not worth a restart). Never raises.
        """
        files = ps.generated_code.all_files()
        if filepath not in files:
            path = self.workspace.abs_path(filepath)
            if path.is_file():
                files[filepath] = path.read_text(encoding="utf-8", errors="replace")
        finding = StaticFinding(
            file=filepath, check=RUNTIME_CHECK, severity=FindingSeverity.ERROR, message=problem,
        )
        try:
            outcome = self._repair_loop(ps, files, [finding])
        except Exception as exc:
            logger.error("[IntegrationAgent] runtime repair of %s failed: %s", filepath, exc)
            return RepairResult()
        survivors = [s for s in outcome.survivors.get(filepath, []) if s.check != RUNTIME_CHECK]
        for survivor in survivors:
            logger.warning("[IntegrationAgent] %s still fails %s after runtime repair: %s",
                           filepath, survivor.check, survivor.message)
        return RepairResult(
            rewritten=filepath in outcome.rewritten,
            survivors=[f"[{s.check}] {s.message}" for s in survivors],
            syntax_error=any(s.check in SYNTAX_CHECKS for s in survivors),
        )

    # ── Repair prompt ──────────────────────────────────────────────────

    def _build_repair_prompt(
        self,
        filepath: str,
        content: str,
        file_errors: list[StaticFinding],
        manifest: Any,
        architecture: Any,
    ) -> str:
        """Repair prompt: task, findings with line numbers, file content, contract excerpt."""
        if any(f.check == RUNTIME_CHECK for f in file_errors):
            intro = (f"The file `{filepath}` is where Runtime verification traced a failure of the "
                     "running app (failure record and triage's reason below).")
        else:
            intro = f"The file `{filepath}` failed the Integration Agent's static checks."
        lines = [
            intro,
            "Fix every real finding below at its cause and return the FULL corrected file content.",
            f"Reply with a single JSON object: {_REPAIR_REPLY_FORMAT}.",
            "Change only what the findings require; keep everything else identical.",
            _DISMISSAL_RULE + " Omit \"code\" when every finding is a false positive.",
            "",
            "## Forbidden workarounds",
            *(f"- {ban}" for ban in _REPAIR_BANS),
            "",
            "## Findings (fix or dismiss ALL of these)",
        ]
        for number, f in enumerate(file_errors, start=1):
            location = f"line {f.line}" if f.line else "file"
            lines.append(f"{number}. [{f.check}] {location}: {f.message}")
            if f.evidence:
                lines.append(f"   Checker saw: {f.evidence}")

        lines += ["", "## Current file content"]
        ext = os.path.splitext(filepath)[1].lstrip(".")
        lines.append(f"```{ext}")
        lines.append(content if content.strip() else "(file content is missing — regenerate it from the contract below)")
        lines.append("```")

        if any(f.check in _HTTP_CHECKS for f in file_errors):
            lines += ["", "## API CONTRACT — endpoints the backend exposes (calls must match these)"]
            contracts = filter_api_contracts_by_relevance(
                getattr(architecture, "api_contracts", None) or [],
                filepath,
                purpose=" ".join(f.message for f in file_errors),
            )
            if not contracts:
                lines.append("(no API contracts available)")
            for contract in contracts:
                lines.append(self._contract_line(contract))

        if any(f.check in _SCHEMA_CHECKS for f in file_errors):
            lines += ["", "## SCHEMA FIELD CONTRACT — valid entities and fields"]
            field_contracts = self._schema_contract_lines(manifest, file_errors)
            lines.extend(field_contracts or ["(no Code Manifest field contracts available)"])

        if any(f.check in PERSISTENCE_CHECKS for f in file_errors):
            contract = architecture.persistence_contract
            lines += ["", render_persistence_contract(contract), "", backend_persistence_rules(contract)]

        fm = getattr(manifest, "files", {}).get(filepath) if manifest is not None else None
        if fm is not None:
            lines += ["", "## FILE CONTRACT — planner contract for this file"]
            if getattr(fm, "purpose", ""):
                lines.append(f"- purpose: {fm.purpose}")
            exports = [e for e in (getattr(fm, "exports", None) or []) if str(e).strip()]
            lines.append(f"- exports: {', '.join(exports) if exports else '(none)'}")
            for export, fields in (getattr(fm, "contract", None) or {}).items():
                rendered = ", ".join(f"{n}: {t}" for n, t in fields.items())
                lines.append(f"- `{export}` fields: {rendered}")
            import_contract = build_import_contract(manifest, filepath)
            if import_contract:
                lines += ["", import_contract]

        return "\n".join(lines)

    @staticmethod
    def _schema_contract_lines(
        manifest: Any,
        file_errors: list[StaticFinding],
    ) -> list[str]:
        """Render the Code Manifest's database field contracts most relevant to schema findings."""
        entries = getattr(manifest, "files", {}) or {}
        context = " ".join(f.message for f in file_errors).lower()
        ranked: list[tuple[int, str, Any]] = []
        for path, entry in entries.items():
            contract = getattr(entry, "contract", None) or {}
            if not contract:
                continue
            terms = {
                str(export).lower()
                for export in contract
            } | {
                str(field).lower()
                for fields in contract.values()
                for field in fields
            }
            score = sum(1 for term in terms if term and term in context)
            is_database = owner_layer(getattr(entry, "agent", "")) == "database"
            ranked.append((score + int(is_database), path, entry))

        lines: list[str] = []
        for _, path, entry in sorted(ranked, key=lambda item: (-item[0], item[1]))[:10]:
            for export, fields in (getattr(entry, "contract", None) or {}).items():
                rendered = ", ".join(f"{name}: {kind}" for name, kind in fields.items())
                lines.append(f"- `{path}` → `{export}` fields: {rendered}")
        return lines

    @staticmethod
    def _contract_line(contract: Any) -> str:
        """One API contract as 'METHOD path — request: ...; response: ...'."""
        if isinstance(contract, dict):
            get = lambda key, default="": contract.get(key, default)  # noqa: E731
        else:
            get = lambda key, default="": getattr(contract, key, default)  # noqa: E731
        line = f"- {str(get('method', '')).upper()} {get('path', '')}".strip()
        for key, label in (("request_body", "request"), ("response_body", "response")):
            body = get(key) or {}
            if body:
                line += f" — {label}: " + ", ".join(f"{n}: {t}" for n, t in body.items())
        return line
