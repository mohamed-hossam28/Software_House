from pydantic import BaseModel, Field
from typing import List, Dict, Any

from backend.core.entity_contract import Entity


# ── Round 1 schemas ───────────────────────────────────────────────────────────
class TechStackSchema(BaseModel):
    tech_stack: Dict[str, str] = Field(default_factory=dict)

class CoreArchitectureSchema(BaseModel):
    tech_stack: Dict[str, str] = Field(default_factory=dict)
    system_components: List[str] = Field(default_factory=list)
    security_requirements: List[str] = Field(default_factory=list)

class SystemComponentsSchema(BaseModel):
    system_components: List[str] = Field(default_factory=list)

class DbSchemaOverviewSchema(BaseModel):
    database_schema_overview: str = ""
    entities: List[Entity] = Field(default_factory=list)

# ── Round 2 schemas ───────────────────────────────────────────────────────────
class APIContractSchema(BaseModel):
    method: str
    path: str
    auth_required: bool
    description: str
    request_body: Dict[str, Any] = Field(default_factory=dict)
    response_body: Dict[str, Any] = Field(default_factory=dict)
    # Lenient on purpose: one bad value must not fail the whole contracts call.
    # agents/architecture.py sanitises these (bad status -> 200, bad error dropped).
    success_status: Any = 200
    errors: Any = Field(default_factory=list)
    used_by_frontend: Any = False

class APIContractsSchema(BaseModel):
    api_contracts: List[APIContractSchema] = Field(default_factory=list)

class SecurityRequirementsSchema(BaseModel):
    security_requirements: List[str] = Field(default_factory=list)

# ── Full schema (kept for backward compat / smoke tests) ─────────────────────
class ArchitectureSchema(BaseModel):
    tech_stack: Dict[str, str] = Field(default_factory=dict)
    system_components: List[str] = Field(default_factory=list)
    api_contracts: List[APIContractSchema] = Field(default_factory=list)
    database_schema_overview: str = ""
    deployment_strategy: str = ""
    security_requirements: List[str] = Field(default_factory=list)
