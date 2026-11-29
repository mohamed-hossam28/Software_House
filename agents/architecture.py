"""
agents/architecture.py
──────────────────────
Architecture Agent — 2 rounds, 3 LLM calls, run via ThreadPoolExecutor.

ROUND 1 (fully independent — run in parallel)
  ├── Call A: core architecture  (tech_stack + system_components + security)
  └── Call B: db_schema_overview

ROUND 2 (depends on Round 1 — single call)
  └── Call C: api_contracts      (needs tech_stack + system_components)

The tech stack is resolved deterministically before Round 1
(TechStackResolver: defaults ← store ← SRS-detected). Call A's proposed
tech_stack can only fill layers the resolver left unspecified; it never
overrides a resolved layer (merge_tech_stack).
"""

import logging
from concurrent.futures import ThreadPoolExecutor, Future
from threading import Lock
from typing import Any, NamedTuple

from pydantic import ValidationError

from .base import BaseAgent
from agents.utils import as_list
from core.entity_contract import (
    FIELD_TYPES,
    Entity,
    render_entity_contract,
    uuid_contract_ids,
    uuid_entity_ids,
)
from core.state import ProjectState, ArchData, SRSData, APIContract, APIErrorCase, classify_complexity, build_persistence_contract, persistence_mandate, DEFAULT_DATABASE, is_supported_database

logger = logging.getLogger(__name__)

MAX_PARALLEL_CALLS = 3

# ── Default tech stack ──────────────────────────────────────────────────────────
DEFAULT_TECH_STACK: dict[str, str] = {
    "backend":  "FastAPI (Python 3.12)",
    "frontend": "React 18 + TypeScript",
    "database": DEFAULT_DATABASE,
    "cache":    "Redis 7",
    "infra":    "Docker + nginx (reverse proxy)",
}

# ── Keyword → canonical technology name ─────────────────────────────────────────
# Used by TechStackResolver.from_srs() to detect user intent from the SRS text.
_LAYER_TECH_MAP: dict[str, dict[str, str]] = {
    "backend": {
        "fastapi":  "FastAPI (Python 3.12)",
        "django":   "Django (Python 3.12)",
        "flask":    "Flask (Python 3.12)",
        "express":  "Express.js (Node.js)",
        "nestjs":   "NestJS (Node.js)",
        "spring":   "Spring Boot (Java 21)",
        "rails":    "Ruby on Rails 7",
        "golang":   "Go 1.22 (net/http)",
        "laravel":  "Laravel 11 (PHP)",
    },
    "frontend": {
        "html":         "HTML5 + CSS3 + Vanilla JavaScript",
        "css":          "HTML5 + CSS3 + Vanilla JavaScript",
        "vanilla":      "HTML5 + CSS3 + Vanilla JavaScript",
        "no framework": "HTML5 + CSS3 + Vanilla JavaScript",
        "htmx":         "HTML5 + HTMX + CSS3",
        "jinja":        "Jinja2 Templates + HTML5 + CSS3",
        "react":        "React 18 + TypeScript",
        "vue":          "Vue 3 + TypeScript",
        "angular":      "Angular 17",
        "next.js":      "Next.js 14 (React)",
        "nextjs":       "Next.js 14 (React)",
        "svelte":       "SvelteKit",
        "nuxt":         "Nuxt 3 (Vue)",
    },
    "database": {
        "postgresql": "PostgreSQL 16",
        "postgres":   "PostgreSQL 16",
        "mysql":      "MySQL 8",
        "mongodb":    "MongoDB 7",
        "sqlite":     "SQLite 3",
        "dynamodb":   "AWS DynamoDB",
        "cassandra":  "Apache Cassandra",
        "supabase":   "Supabase (PostgreSQL)",
    },
    "cache": {
        "redis":     "Redis 7",
        "memcached": "Memcached",
        "valkey":    "Valkey 7",
    },
    "infra": {
        "docker":      "Docker + nginx (reverse proxy)",
        "kubernetes":  "Kubernetes + Helm",
        "k8s":         "Kubernetes + Helm",
        "aws":         "AWS (ECS + RDS + ElastiCache)",
        "gcp":         "GCP (Cloud Run + Cloud SQL)",
        "azure":       "Azure (Container Apps)",
        "vercel":      "Vercel + Railway",
        "heroku":      "Heroku",
    },
}


class ResolvedStack(NamedTuple):
    """The resolver's authoritative stack plus the assumptions it made resolving it."""
    stack:       dict[str, str]
    assumptions: list[str]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  TechStackResolver                                                          ║
# ║  ─────────────────                                                          ║
# ║  Merges three sources (SRS, store, defaults) into one authoritative stack.  ║
# ║  Swap out from_store() when the persistent store is built.                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
class TechStackResolver:
    """
    Resolves the tech stack with clear priority:

      SRS constraints/assumptions  (highest — explicit user intent)
            ↑ overrides
      Persistent user preference store   (stored from previous projects / settings)
            ↑ overrides
      DEFAULT_TECH_STACK                 (sensible fallback for every layer)
    """

    # ── Source 1: SRS text scanner ───────────────────────────────────────────────
    @classmethod
    def from_srs(cls, srs: SRSData) -> dict[str, str]:
        """
        Scan SRS constraints and assumptions for technology keywords.
        Returns only the layers where a clear preference was detected.
        """
        # Combine the text fields most likely to contain tech preferences
        combined_text = " ".join([
            *srs.functional_requirements,
            *srs.non_functional_requirements,
            *srs.constraints,
            *srs.assumptions,
            srs.raw_prompt,
        ]).lower()

        detected: dict[str, str] = {}
        for layer, keywords in _LAYER_TECH_MAP.items():
            for keyword, canonical in keywords.items():
                if keyword in combined_text:
                    detected[layer] = canonical
                    logger.debug(
                        "[TechStackResolver] SRS detected '%s' → layer '%s' = '%s'",
                        keyword, layer, canonical,
                    )
                    break   # first match wins per layer

        return detected

    # ── Source 2: Persistent user preference store (STUB) ───────────────────────
    @classmethod
    def from_store(cls, project_id: str) -> dict[str, str]:
        """
        Load the user's saved tech-stack preferences from the preference store.

        STUB — returns an empty dict until the store / checkpointer is wired up.
        When the store is built, replace the body with:

            from memory.store import PreferenceStore
            return PreferenceStore.get_tech_stack(project_id) or {}

        The store is expected to return a dict[str, str] shaped identically to
        DEFAULT_TECH_STACK — only include layers the user has a saved preference for.
        """
        # TODO: wire to PreferenceStore when memory layer is implemented
        _ = project_id  # suppress "unused" warning
        return {}

    # ── Resolver ─────────────────────────────────────────────────────────────────
    @classmethod
    def resolve(cls, state: ProjectState) -> ResolvedStack:
        """
        Merge all three sources.  Higher-priority sources overwrite lower ones
        only for layers they have an opinion on — layers with no preference fall
        through to the default.

        Priority (highest → lowest):
          1. SRS-detected preferences
          2. Store preferences
          3. DEFAULT_TECH_STACK

        The unsupported-database policy lives here and nowhere else: a database
        missing from the supported-database table is replaced by
        DEFAULT_DATABASE, and the substitution is recorded as an assumption.
        """
        stack: dict[str, str] = {**DEFAULT_TECH_STACK}

        store_prefs = cls.from_store(state.project_id)
        if store_prefs:
            stack.update(store_prefs)
            logger.info(
                "[TechStackResolver] store overrode %d layer(s): %s",
                len(store_prefs), list(store_prefs.keys()),
            )

        srs_prefs = cls.from_srs(state.requirements)
        if srs_prefs:
            stack.update(srs_prefs)
            logger.info(
                "[TechStackResolver] SRS overrode %d layer(s): %s",
                len(srs_prefs), list(srs_prefs.keys()),
            )

        assumptions: list[str] = []
        requested_db = stack.get("database", "")
        if not is_supported_database(requested_db):
            if requested_db:
                assumptions.append(f"{requested_db} is not supported; using {DEFAULT_DATABASE}")
                logger.warning("[TechStackResolver] %s", assumptions[-1])
            stack["database"] = DEFAULT_DATABASE

        return ResolvedStack(stack, assumptions)


# ── Helpers ──────────────────────────────────────────────────────────────────────
def merge_tech_stack(resolved: dict[str, str], llm_proposed: dict[str, str]) -> dict[str, str]:
    """Merge the LLM's proposed stack under the resolver's: the resolver always wins.

    LLM layer names are compared case- and whitespace-insensitively, so e.g.
    "Database" cannot sit next to a resolved "database". LLM layers with blank
    values are dropped.
    """
    resolved_layers = {layer.strip().lower() for layer in resolved}
    merged: dict[str, str] = {}
    for layer, tech in llm_proposed.items():
        key = layer.strip().lower()
        if key and key not in resolved_layers and tech.strip():
            merged[key] = tech.strip()
    return {**merged, **resolved}


def _bullet_list(items: list[str]) -> str:
    if not items:
        return "  (none)"
    return "\n".join(f"  {i + 1}. {item}" for i, item in enumerate(items))


def _tech_stack_table(stack: dict[str, str]) -> str:
    """Format the resolved stack as a readable markdown table for the LLM."""
    rows = [f"| {layer:<10} | {tech} |" for layer, tech in stack.items()]
    header = "| Layer      | Technology |\n|------------|------------|"
    return header + "\n" + "\n".join(rows)


def _validated_contracts(raw: Any) -> list[APIContract]:
    """Parse raw LLM output into a list of typed APIContract objects."""
    if not isinstance(raw, list):
        logger.warning("[ArchitectureAgent] api_contracts is not a list — ignoring.")
        return []
    valid: list[APIContract] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            logger.warning("[ArchitectureAgent] contract[%d] is not a dict — skipped.", i)
            continue
        if not all(k in item for k in ("method", "path")):
            logger.warning(
                "[ArchitectureAgent] contract[%d] missing method/path — skipped.", i
            )
            continue
        # Normalise request/response field names — accept both old and new keys
        req_body = item.get("request_body") or item.get("request", {})
        res_body = item.get("response_body") or item.get("response", {})
        valid.append(APIContract(
            method        = str(item.get("method", "")).upper(),
            path          = str(item.get("path",   "")),
            auth_required = bool(item.get("auth_required", True)),
            description   = str(item.get("description", "")),
            request_body  = {str(k): str(v) for k, v in req_body.items()} if isinstance(req_body, dict) else {},
            response_body = {str(k): str(v) for k, v in res_body.items()} if isinstance(res_body, dict) else {},
            success_status   = _success_status(item.get("success_status")),
            errors           = _error_cases(item.get("errors")),
            used_by_frontend = _flag(item.get("used_by_frontend")),
        ))
    return valid


def _validated_entities(raw: Any) -> list[Entity]:
    """Parse raw LLM entities into Entity objects; an invalid one is skipped with a warning."""
    entities: list[Entity] = []
    for i, item in enumerate(raw if isinstance(raw, list) else []):
        try:
            entities.append(item if isinstance(item, Entity) else Entity.model_validate(item))
        except ValidationError as exc:
            logger.warning("[ArchitectureAgent] entity[%d] is invalid — skipped: %s", i, exc)
    return entities


def _success_status(raw: Any) -> int:
    """The route's 2xx success status; anything else falls back to 200."""
    try:
        status = int(raw)
    except (TypeError, ValueError):
        return 200
    return status if 200 <= status <= 299 else 200


def _flag(raw: Any) -> bool:
    """True only for True or the strings "true"/"1"/"yes" (any case); "false" stays False."""
    if isinstance(raw, bool):
        return raw
    return isinstance(raw, str) and raw.strip().lower() in ("true", "1", "yes")


def _error_cases(raw: Any) -> list[APIErrorCase]:
    """The route's error cases; an entry that is not a valid status + condition is dropped."""
    if not isinstance(raw, list):
        return []
    cases: list[APIErrorCase] = []
    for item in raw:
        try:
            cases.append(APIErrorCase.model_validate(item))
        except ValidationError:
            logger.warning("[ArchitectureAgent] invalid error case %r - skipped.", item)
    return cases


#: The route Runtime verification polls to tell when the app is up.
HEALTH_CONTRACT = APIContract(
    method="GET", path="/health", auth_required=False,
    description="Health check: answers once the app is up.",
    response_body={"status": "str"}, success_status=200, used_by_frontend=False,
)


def with_health_route(contracts: list[APIContract]) -> list[APIContract]:
    """The contracts with GET /health appended when they lack it; unchanged otherwise.

    No contracts means the contracts call failed: return them empty rather than
    hide the failure behind a lone /health.
    """
    if not contracts or any(c.method == "GET" and c.path.rstrip("/") == "/health" for c in contracts):
        return contracts
    return [*contracts, HEALTH_CONTRACT.model_copy(deep=True)]


def _srs_block(srs: SRSData) -> str:
    """Format the full SRS into a reusable prompt block for Round 1 calls."""
    return (
        "## Software Requirements Specification\n\n"
        "### Functional Requirements\n"
        f"{_bullet_list(srs.functional_requirements)}\n\n"
        "### Non-Functional Requirements\n"
        f"{_bullet_list(srs.non_functional_requirements)}\n\n"
        "### Constraints\n"
        f"{_bullet_list(srs.constraints)}\n\n"
        "### Assumptions\n"
        f"{_bullet_list(srs.assumptions)}\n\n"
        "### Out of Scope\n"
        f"{_bullet_list(srs.out_of_scope)}\n"
    )


def _db_srs_block(srs: SRSData) -> str:
    """Format functional requirements and constraints into a focused prompt block for DB Schema design."""
    return (
        "## Software Requirements Specification\n\n"
        "### Functional Requirements\n"
        f"{_bullet_list(srs.functional_requirements)}\n\n"
        "### Constraints\n"
        f"{_bullet_list(srs.constraints)}\n"
    )


def _srs_summary_block(srs: SRSData, stack: dict[str, str]) -> str:
    """Format a condensed SRS summary (functional requirements + tech stack) for Round 2 & 3 calls to minimize token usage."""
    return (
        "## Requirements & Tech Stack Summary\n\n"
        "### Functional Requirements\n"
        f"{_bullet_list(srs.functional_requirements)}\n\n"
        "### Tech Stack\n"
        f"{_tech_stack_table(stack)}\n"
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Per-call system / user prompts                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

_BASE_SYSTEM = (
    "You are a principal software architect with 20+ years of experience "
    "designing production-grade, cloud-native systems.\n"
    "Respond with a SINGLE valid JSON object — no prose outside the JSON."
)

# ── Round 1 prompts ──────────────────────────────────────────────────────────

CORE_ARCH_SYSTEM = _BASE_SYSTEM + """
Your tasks for the given software requirement specification (SRS):
1. The "Resolved Tech Stack" table is FINAL — do not change, repeat, or override any layer it lists. In "tech_stack", include ONLY additional layers the table does not specify that this system genuinely needs (e.g. message queue, search engine, object storage). If no extra layer is needed, return an empty object.
2. List every high-level service/component the system needs (e.g. AuthService, BoardService, NotificationService, APIGateway, etc.). Be exhaustive.
3. Define security requirements (auth strategy, RBAC roles, data encryption, rate limiting, CORS policy, secrets management).

Return JSON:
{
  "tech_stack": {"<layer>": "<technology + version>", ...},
  "system_components": ["<ServiceName: one-line description>", ...],
  "security_requirements": ["<requirement statement>", ...]
}
"""

DB_SCHEMA_SYSTEM = _BASE_SYSTEM + """
Your task: produce
1. a database schema overview — entity names and their primary relationships
   (NO DDL, NO SQL — just entity names and how they relate), and
2. the Entity Contract — every persisted entity with its model name, table name and
   every field. The database AND backend code both follow it exactly.
   Each field's "type" MUST be one of: """ + " | ".join(FIELD_TYPES) + """.
   Give every entity exactly one primary-key field; use "max_length" only for "str"
   and "default" (as a string) only when the field has one.
   Ids are ALWAYS UUIDs: every entity's primary key is a field named "id" of type
   "uuid", and every field that references another entity's id (a foreign key such
   as "user_id") is "uuid" too. Never use "int" for an id.
Return JSON:
{"database_schema_overview": "<multiline string: entity → related entities>",
 "entities": [
   {"name": "<ModelName>", "table": "<table_name>",
    "fields": [{"name": "<field>", "type": "<type>", "nullable": true|false,
                "primary_key": true|false, "max_length": <int or null>, "default": "<value or null>"}]}
 ]}
"""

# ── Round 2 prompt ───────────────────────────────────────────────────────────

API_CONTRACTS_SYSTEM = _BASE_SYSTEM + """
Your task: list every REST API endpoint the backend must expose.
Tag each endpoint with an owner_component from the system_components list.
Include realistic request_body and response_body shapes (field names + types as strings).
Entity data uses exactly the fields and types of the Entity Contract you are given.
Ids are ALWAYS UUIDs: every "id" field and every field naming another entity's id
(e.g. "user_id") has type "uuid" in request_body and response_body, a by-id path
parameter such as {id} is a UUID string, and a malformed id fails with 422 ("the id
is not a valid UUID"). Never use "int" for an id.
For every endpoint also give:
- "success_status": the 2xx status it returns on success (e.g. 200 read/update, 201 create, 204 delete).
- "errors": every way it fails, each a 4xx/5xx "status" plus the "condition" when it happens
  (e.g. {"status":404,"condition":"no todo has that id"}, {"status":422,"condition":"the title is blank"}).
- "used_by_frontend": true when the frontend calls it, false otherwise.
Include "GET /health" (no auth, returns {"status":"str"}).
The backend serves the frontend at "/": NEVER plan a separate "/static/..." route
(or any other route) for frontend assets.
Return JSON:
{"api_contracts": [
  {"method":"<HTTP verb>","path":"<URL>","auth_required":true|false,
   "description":"<what it does>","owner_component":"<ServiceName>",
   "request_body":{"<field>":"<type>"},"response_body":{"<field>":"<type>"},
   "success_status":<2xx int>,"errors":[{"status":<4xx/5xx int>,"condition":"<when>"}],
   "used_by_frontend":true|false}
]}
"""


def _complexity_block(tier: str) -> str:
    """Calibrate output size/complexity to user intent (Problem 4).

    Every tier carries the persistence mandate: every run has a database.
    """
    constraints = {
        "MINIMAL": (
            "Maximum 10 files total.\n"
            "- No authentication or user management.\n"
            "- Single database table (no users table unless explicitly requested).\n"
            "- Minimal CSS — clean but not elaborate.\n"
            "- No state management libraries.\n"
            "- No notification/modal/loading/empty-state components unless explicitly requested.\n"
            "- Only system components the feature truly needs."
        ),
        "STANDARD": (
            "Full CRUD, optional authentication, moderate styling.\n"
            "- Include only components/services the requirements actually describe.\n"
            "- Avoid speculative features (notifications, RBAC, CI/CD) unless requested."
        ),
        "ENTERPRISE": (
            "Full authentication, RBAC, monitoring, CI/CD, Docker as warranted.\n"
            "- You may be exhaustive, but every component must map to a stated requirement."
        ),
    }
    return (
        f"## Complexity: {tier}\n"
        "Calibrate the architecture to this tier. Do not over-engineer beyond the tier.\n"
        + constraints.get(tier, constraints["STANDARD"])
        + "\n" + persistence_mandate(tier)
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ArchitectureAgent                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
class ArchitectureAgent(BaseAgent):
    """
    Reads the completed SRS from ProjectState.requirements and writes a fully
    populated ArchData into ProjectState.architecture.

    Executes 3 focused LLM calls across 2 dependency-resolved rounds:
      Round 1 (2 parallel calls): Call A (Core Architecture: tech stack + components + security), Call B (DB Schema Overview)
      Round 2 (1 call): Call C (API Contracts, using output of Round 1)
    """

    @property
    def system_prompt(self) -> str:
        return _BASE_SYSTEM


    # ── Individual sub-call workers ──────────────────────────────────────────

    def _call_core_architecture(self, srs_text: str, stack_table: str, complexity_block: str,
                                 results: dict, lock: Lock, state: ProjectState) -> None:
        prompt = f"## Resolved Tech Stack (final — do not override)\n{stack_table}\n\n{complexity_block}\n\n{srs_text}\n```json\n"
        try:
            from agents.schemas.architecture import CoreArchitectureSchema
            raw = self._call_with_system(CORE_ARCH_SYSTEM, prompt, "arch-core", state=state, lock=lock)
            data = self.extract_json_and_validate(raw, CoreArchitectureSchema, state=state, lock=lock)
            with lock:
                results["tech_stack"] = data.get("tech_stack", {})
                results["system_components"] = data.get("system_components", [])
                results["security_requirements"] = data.get("security_requirements", [])
            logger.info("[ArchitectureAgent] ✓ core_architecture complete (tech_stack, system_components, security)")
        except Exception as exc:
            logger.error("[ArchitectureAgent] core_architecture failed: %s", exc)
            with lock:
                state.log_error(self.name, f"core_architecture sub-call failed: {exc}")

    def _call_db_schema(self, db_srs_text: str,
                        results: dict, lock: Lock, state: ProjectState) -> None:
        try:
            from agents.schemas.architecture import DbSchemaOverviewSchema
            raw = self._call_with_system(DB_SCHEMA_SYSTEM, db_srs_text + "\n```json\n", "arch-db", state=state, lock=lock)
            data = self.extract_json_and_validate(raw, DbSchemaOverviewSchema, state=state, lock=lock)
            with lock:
                results["database_schema_overview"] = data.get("database_schema_overview", "")
                results["entities"] = data.get("entities", [])
            logger.info("[ArchitectureAgent] ✓ db_schema_overview complete")
        except Exception as exc:
            logger.error("[ArchitectureAgent] db_schema_overview failed: %s", exc)
            with lock:
                state.log_error(self.name, f"db_schema_overview sub-call failed: {exc}")

    def _call_api_contracts(self, srs_summary_text: str, tech_stack: dict, components: list,
                            results: dict, lock: Lock, state: ProjectState,
                            entities: list[Entity] | None = None) -> None:
        context = (
            f"## System Components\n" +
            "\n".join(f"- {c}" for c in components) + "\n\n" +
            render_entity_contract(entities or []) + "\n\n" +
            srs_summary_text + "\n```json\n"
        )
        try:
            from agents.schemas.architecture import APIContractsSchema
            raw = self._call_with_system(API_CONTRACTS_SYSTEM, context, "arch-api", state=state, lock=lock)
            data = self.extract_json_and_validate(raw, APIContractsSchema, state=state, lock=lock)
            with lock:
                results["api_contracts"] = data.get("api_contracts", [])
            logger.info("[ArchitectureAgent] ✓ api_contracts complete")
        except Exception as exc:
            logger.error("[ArchitectureAgent] api_contracts failed: %s", exc)
            with lock:
                state.log_error(self.name, f"api_contracts sub-call failed: {exc}")

    # ── Main execution ───────────────────────────────────────────────────────
    def _work(self, ps: ProjectState) -> None:
        # Resolve tech stack deterministically (no LLM needed)
        authoritative_stack, stack_assumptions = TechStackResolver.resolve(ps)
        # The Persistence Contract comes first: every prompt below may depend on it.
        # The resolver always yields a supported database, and it wins the merge.
        persistence_contract = build_persistence_contract(authoritative_stack["database"])
        stack_table = _tech_stack_table(authoritative_stack)
        srs_text = _srs_block(ps.requirements)
        db_srs_text = _db_srs_block(ps.requirements)

        logger.info("[ArchitectureAgent] resolved tech stack: %s", authoritative_stack)

        results: dict[str, Any] = {}
        state_lock = Lock()

        # ── Complexity calibration (Problem 4) ─────────────────────────────────
        tier = classify_complexity(getattr(ps.requirements, "raw_prompt", ""))
        complexity_block = _complexity_block(tier)
        results["complexity_tier"] = tier
        logger.info("[ArchitectureAgent] complexity tier: %s", tier)

        # ── ROUND 1: Call A (Core Arch) + Call B (DB Schema) [Parallel] ───────
        logger.info("[ArchitectureAgent] ── Round 1/2 (2 parallel calls: Core Arch & DB Schema) ──")
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL_CALLS) as pool:
            futures: list[Future] = [
                pool.submit(self._call_core_architecture, srs_text, stack_table, complexity_block,
                            results, state_lock, ps),
                pool.submit(self._call_db_schema, db_srs_text,
                            results, state_lock, ps),
            ]
            for f in futures:
                f.result()

        # Resolver output is authoritative; the LLM only fills unspecified layers
        merged_stack = merge_tech_stack(authoritative_stack, results.get("tech_stack", {}))
        results["tech_stack"] = merged_stack

        srs_summary_text = _srs_summary_block(ps.requirements, merged_stack)
        # Ids are always UUIDs; the API call codes against these exact entities.
        entities = uuid_entity_ids(_validated_entities(results.get("entities", [])))

        # ── ROUND 2: Call C (API Contracts) [Waits for Round 1] ───────────────
        logger.info("[ArchitectureAgent] ── Round 2/2 (1 call: API Contracts) ──")
        self._call_api_contracts(
            srs_summary_text,
            merged_stack,
            results.get("system_components", []),
            results,
            state_lock,
            ps,
            entities,
        )

        ps.architecture = ArchData(
            tech_stack               = merged_stack,
            system_components        = as_list(results.get("system_components", [])),
            api_contracts            = with_health_route(
                uuid_contract_ids(_validated_contracts(results.get("api_contracts", [])))
            ),
            database_schema_overview = str(results.get("database_schema_overview", "")).strip(),
            entities                 = entities,
            security_requirements    = as_list(results.get("security_requirements", [])),
            deployment_strategy      = "",
            diagrams                 = [],
            complexity_tier          = str(results.get("complexity_tier", "STANDARD")),
            persistence_contract     = persistence_contract,
            assumptions              = stack_assumptions,
        )

        logger.info(
            "[ArchitectureAgent] architecture complete — "
            "%d components, %d endpoints.",
            len(ps.architecture.system_components),
            len(ps.architecture.api_contracts),
        )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  Quick smoke-test  (run:  python -m agents.architecture)                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    import json

    print("\n" + "=" * 60)
    print("ArchitectureAgent — local smoke-test (no LLM call)")
    print("=" * 60)

    from core.state import ProjectState, SRSData

    # ── TechStackResolver.from_srs ──────────────────────────────────────────────
    srs = SRSData(
        raw_prompt="Build a todo app using FastAPI and React with PostgreSQL.",
        constraints=["Must use FastAPI", "Must use PostgreSQL"],
        assumptions=[],
    )
    detected = TechStackResolver.from_srs(srs)
    assert "backend"  in detected and "fastapi"  in detected["backend"].lower(),  "FAIL: FastAPI not detected"
    assert "database" in detected and "postgres" in detected["database"].lower(), "FAIL: PostgreSQL not detected"
    assert "frontend" in detected and "react"    in detected["frontend"].lower(), "FAIL: React not detected"
    print("[PASS] TechStackResolver.from_srs — FastAPI, React, PostgreSQL detected")

    # ── TechStackResolver.resolve — SRS overrides default ──────────────────────
    state = ProjectState(project_id="arch-test", project_name="arch-test")
    state.requirements = srs
    resolved = TechStackResolver.resolve(state).stack
    assert resolved["backend"]  == detected["backend"],  "FAIL: SRS backend pref not applied"
    assert resolved["database"] == detected["database"], "FAIL: SRS database pref not applied"
    # Layers without SRS opinion fall through to DEFAULT_TECH_STACK
    assert "cache" in resolved, "FAIL: cache layer should fall through to default"
    print("[PASS] TechStackResolver.resolve — SRS overrides, defaults fill gaps")

    # ── _validated_contracts ────────────────────────────────────────────────────
    raw_contracts = [
        {"method": "post", "path": "/auth/login",    "auth_required": False,
         "description": "Login", "request_body": {"email": "str"}, "response_body": {"token": "str"}},
        {"method": "get",  "path": "/users/me",      "auth_required": True,
         "description": "Get me"},
        # Missing required field (no path) — must be dropped
        {"method": "delete", "description": "No path"},
        # Not a dict — must be dropped
        "bad_item",
    ]
    contracts = _validated_contracts(raw_contracts)
    assert len(contracts) == 2,                                 "FAIL: expected 2 valid contracts"
    assert contracts[0].method == "POST",                       "FAIL: method should be uppercased"
    assert contracts[0].auth_required is False,                 "FAIL: auth_required wrong"
    assert contracts[0].request_body == {"email": "str"},       "FAIL: request_body wrong"
    assert contracts[0].response_body == {"token": "str"},      "FAIL: response_body wrong"
    assert contracts[1].request_body == {},                     "FAIL: missing request_body should default to {}"
    print("[PASS] _validated_contracts — 2 valid APIContract objects, bad items dropped")

    print("\n" + "=" * 60)
    print("All ArchitectureAgent smoke-tests PASSED")
    print("=" * 60 + "\n")
