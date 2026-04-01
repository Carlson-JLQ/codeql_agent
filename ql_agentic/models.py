from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


class QueryStage(str, Enum):
    FROM = "from"
    WHERE = "where"
    SELECT = "select"
    HELPER_PREDICATE = "helper_predicate"
    UNKNOWN = "unknown"


class NextAction(str, Enum):
    REPAIR_LOCAL = "repair_local"
    REPLAN_AND_REGENERATE = "replan_and_regenerate"
    STOP = "stop"


class QueryPlanNodeKind(str, Enum):
    SOURCE = "source"
    SINK = "sink"
    BINDING = "binding"
    USE = "use"
    GUARD = "guard"
    SANITIZER = "sanitizer"
    STATE = "state"
    REPORT = "report"
    SELECT = "select"
    TRANSFORM = "transform"
    GENERIC = "generic"


class QueryPlanEdgeRelation(str, Enum):
    FLOWS_TO = "flows_to"
    BINDS_TO = "binds_to"
    GUARDS = "guards"
    DOMINATES = "dominates"
    POST_DOMINATES = "post_dominates"
    SANITIZES = "sanitizes"
    REPORTS_ON = "reports_on"
    UPDATES_STATE = "updates_state"
    VIOLATES = "violates"
    REFINES = "refines"
    DEPENDS_ON = "depends_on"


class QueryPlanHoleKind(str, Enum):
    PREDICATE_REFINEMENT = "predicate_refinement"
    PREDICATE_DISJUNCT = "predicate_disjunct"
    SOURCE_REFINEMENT = "source_refinement"
    GUARD_REFINEMENT = "guard_refinement"
    RELATION_REFINEMENT = "relation_refinement"
    REPORT_REFINEMENT = "report_refinement"


@dataclass(slots=True)
class RuleSpec:
    rule_id: str
    title: str
    description: str
    language: str
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TestCase:
    case_id: str
    source_path: str
    db_path: str = ""
    label: str = "positive"
    case_summary: str = ""


@dataclass(slots=True)
class TestSuiteSpec:
    language: str
    test_cases: list[TestCase]

    @property
    def positive_cases(self) -> list[TestCase]:
        return [case for case in self.test_cases if case.label == "positive"]

    @property
    def negative_cases(self) -> list[TestCase]:
        return [case for case in self.test_cases if case.label == "negative"]


@dataclass(slots=True)
class RunConfig:
    max_rounds: int = 4
    max_compile_fix_rounds: int = 2
    max_stagnation_rounds: int = 2
    top_k: int = 5
    work_dir: str = "runs"
    output_root: str = "runs"
    run_name: str = ""
    save_artifacts: bool = True
    max_positive_cases: int = 0
    max_negative_cases: int = 0
    enable_progress_logs: bool = True
    enable_python_tools: bool = True
    enable_llm: bool = True
    llm_temperature: float = 0.2
    llm_timeout_seconds: int = 120
    llm_max_tool_rounds: int = 1
    enable_agentic_retrieval: bool = True
    allow_heuristic_fallback: bool = True
    enable_compile_salvage: bool = False
    use_real_codeql: bool = True
    codeql_binary: str = "codeql"
    codeql_search_path: str = ""
    query_pack_root: str = ""
    query_output_subdir: str = "ql_agentic_runs"
    reuse_existing_databases: bool = True
    auto_create_databases: bool = True
    compile_command: list[str] = field(default_factory=list)
    analyze_command: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Subgoal:
    goal: str
    success_criteria: str
    retrieval_hints: list[str] = field(default_factory=list)
    source_preferences: list[str] = field(default_factory=list)


@dataclass(slots=True)
class SubgoalPlan:
    round_id: int
    subgoals: list[Subgoal]
    preferred_graph_families: list[str] = field(default_factory=list)
    family_rationale: str = ""
    repair_focus: str = ""
    notes: str = ""


@dataclass(slots=True)
class ValidationFeedback:
    compile_status: str = "unknown"
    compile_errors: list[str] = field(default_factory=list)
    false_positives: list[str] = field(default_factory=list)
    false_negatives: list[str] = field(default_factory=list)
    failed_case_summaries: list[str] = field(default_factory=list)
    diagnosis_labels: list[str] = field(default_factory=list)


@dataclass(slots=True)
class CandidateQuery:
    query_text: str
    imports: list[str] = field(default_factory=list)
    referenced_symbols: list[str] = field(default_factory=list)
    generation_rationale: str = ""


@dataclass(slots=True)
class QueryPlanNode:
    node_id: str
    kind: str
    label: str = ""
    operator: str = ""
    properties: dict[str, Any] = field(default_factory=dict)

    def operator_name(self) -> str:
        return (self.operator or str(self.properties.get("operator", ""))).strip()


@dataclass(slots=True)
class QueryPlanEdge:
    source_id: str
    target_id: str
    relation: str
    required: bool = True
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QueryPlanHole:
    hole_id: str
    target_node_id: str
    description: str
    hole_kind: str = QueryPlanHoleKind.PREDICATE_REFINEMENT.value
    status: str = "open"
    content: str = ""


@dataclass(slots=True)
class QueryPlanGraph:
    graph_id: str
    language: str
    intent: str
    nodes: list[QueryPlanNode] = field(default_factory=list)
    edges: list[QueryPlanEdge] = field(default_factory=list)
    holes: list[QueryPlanHole] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    notes: str = ""

    def node_map(self) -> dict[str, QueryPlanNode]:
        return {node.node_id: node for node in self.nodes}

    def get_node(self, node_id: str) -> QueryPlanNode | None:
        return self.node_map().get(node_id)

    def nodes_by_kind(self, kind: str) -> list[QueryPlanNode]:
        normalized_kind = str(kind).strip()
        return [node for node in self.nodes if node.kind == normalized_kind]

    def open_holes(self) -> list[QueryPlanHole]:
        return [hole for hole in self.holes if hole.status == "open"]


@dataclass(slots=True)
class OperatorPlan:
    plan_kind: str
    language: str
    source_operator: str
    source_names: list[str] = field(default_factory=list)
    sink_operator: str = ""
    guard_operators: list[str] = field(default_factory=list)
    require_same_definition: bool = False
    require_use: bool = True
    allow_nonlocal_flow_fallback: bool = False
    notes: str = ""


@dataclass(slots=True)
class ValidationReport:
    compile_success: bool
    compile_fix_rounds: int
    compile_repair_trace: list[str]
    test_metrics: dict[str, int]
    failed_cases: list[str]
    diagnosis_labels: list[str]
    next_action: NextAction
    query_path: str = ""
    final_query_text: str = ""
    case_result_counts: dict[str, int] = field(default_factory=dict)
    analysis_errors: list[str] = field(default_factory=list)
    compile_errors: list[str] = field(default_factory=list)
    compile_error_history: list[str] = field(default_factory=list)
    used_compile_salvage: bool = False


@dataclass(slots=True)
class ApiSymbolRecord:
    symbol_id: str
    language: str
    kind: str
    name: str
    qualified_name: str
    signature: str
    args: list[dict[str, str]]
    return_type: str
    comments: str
    body: str
    source_file: str
    pack: str
    aliases: list[str] = field(default_factory=list)
    related_symbols: list[str] = field(default_factory=list)


@dataclass(slots=True)
class MetaOperationRecord:
    op_id: str
    language: str
    meta_op: str
    meta_impl: str
    reference_path: str
    operation_type: str
    used_symbols: list[str]
    query_stage: QueryStage
    applicable_scenarios: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ExampleQueryRecord:
    example_id: str
    language: str
    reference_path: str
    query_text: str
    metadata: dict[str, Any]
    imports: list[str]
    defined_predicates: list[str]
    used_symbols: list[str]
    query_kind: str
    tags: list[str]


@dataclass(slots=True)
class DocChunkRecord:
    doc_id: str
    language: str
    title: str
    section: str
    chunk_text: str
    doc_type: str
    mentioned_symbols: list[str]
    mentioned_imports: list[str]
    source_url_or_path: str


@dataclass(slots=True)
class KnowledgeBundle:
    symbols: list[ApiSymbolRecord] = field(default_factory=list)
    meta_operations: list[MetaOperationRecord] = field(default_factory=list)
    examples: list[ExampleQueryRecord] = field(default_factory=list)
    docs: list[DocChunkRecord] = field(default_factory=list)


@dataclass(slots=True)
class RunTrace:
    round_id: int
    plan: SubgoalPlan
    retrieval_summary: dict[str, list[str]]
    query_text: str
    validation_report: ValidationReport
    tool_traces: list[str] = field(default_factory=list)


@dataclass(slots=True)
class KnowledgeBasePaths:
    root: Path
    api_symbols_path: Path
    meta_operations_path: Path
    example_queries_path: Path
    docs_path: Path
