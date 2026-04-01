from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .models import (
    QueryPlanEdge,
    QueryPlanEdgeRelation,
    QueryPlanGraph,
    QueryPlanHole,
    QueryPlanHoleKind,
    QueryPlanNode,
    QueryPlanNodeKind,
    RuleSpec,
)


CPP_ALLOCATION_FUNCTIONS = ("malloc", "calloc", "realloc")
CPP_COMMON_SOURCE_FUNCTIONS = ("getenv", "recv", "read", "fgets", "scanf", "gets", "argv")
CPP_COMMON_SINK_FUNCTIONS = ("strcpy", "strcat", "memcpy", "sprintf", "snprintf", "system", "execvp")
CPP_COMMON_SANITIZERS = ("strlen", "strnlen", "strncmp", "memchr")
QUERY_PLAN_NODE_KINDS = {item.value for item in QueryPlanNodeKind}
QUERY_PLAN_EDGE_RELATIONS = {item.value for item in QueryPlanEdgeRelation}
QUERY_PLAN_HOLE_KINDS = {item.value for item in QueryPlanHoleKind}
DEFAULT_OPERATOR_BY_KIND = {
    QueryPlanNodeKind.SOURCE.value: "source_observation",
    QueryPlanNodeKind.SINK.value: "sink_observation",
    QueryPlanNodeKind.BINDING.value: "value_binding",
    QueryPlanNodeKind.USE.value: "data_use",
    QueryPlanNodeKind.GUARD.value: "control_guard",
    QueryPlanNodeKind.SANITIZER.value: "sanitizer_filter",
    QueryPlanNodeKind.STATE.value: "state_transition",
    QueryPlanNodeKind.REPORT.value: "report_finding",
    QueryPlanNodeKind.SELECT.value: "select_use",
    QueryPlanNodeKind.TRANSFORM.value: "data_transform",
    QueryPlanNodeKind.GENERIC.value: "generic_operator",
}


def _dedupe(items: Iterable[str]) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _safe_rule_id(text: str) -> str:
    lowered = "".join(ch.lower() if ch.isalnum() else "-" for ch in text)
    parts = [part for part in lowered.split("-") if part]
    return "-".join(parts) or "generated-query"


def _normalize_message(text: str) -> str:
    return " ".join(text.replace('"', "'").split())


@dataclass(slots=True)
class OperatorSpec:
    operator_id: str
    language: str
    node_kind: str
    description: str
    required_properties: list[str] = field(default_factory=list)
    optional_properties: list[str] = field(default_factory=list)
    allowed_outgoing_relations: list[str] = field(default_factory=list)
    allowed_incoming_relations: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class QueryPlanValidationIssue:
    level: str
    code: str
    message: str
    ref: str = ""


@dataclass(slots=True)
class QueryPlanValidationResult:
    normalized_graph: QueryPlanGraph
    errors: list[QueryPlanValidationIssue] = field(default_factory=list)
    warnings: list[QueryPlanValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        return not self.errors

    def add_error(self, code: str, message: str, ref: str = "") -> None:
        self.errors.append(QueryPlanValidationIssue(level="error", code=code, message=message, ref=ref))

    def add_warning(self, code: str, message: str, ref: str = "") -> None:
        self.warnings.append(QueryPlanValidationIssue(level="warning", code=code, message=message, ref=ref))


@dataclass(slots=True)
class QueryPlanCompileResult:
    query_text: str
    normalized_graph: QueryPlanGraph
    validation: QueryPlanValidationResult
    compiler_name: str = ""


@dataclass(slots=True)
class QueryPlanFamilySpec:
    intent: str
    description: str
    supported_languages: list[str] = field(default_factory=list)
    required_operators: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)


class OperatorLibrary:
    def __init__(self, specs: Iterable[OperatorSpec]) -> None:
        self._specs = {(spec.language, spec.operator_id): spec for spec in specs}

    def get(self, operator_id: str, language: str) -> OperatorSpec | None:
        return self._specs.get((language, operator_id)) or self._specs.get(("*", operator_id))

    def default_operator_for_kind(self, kind: str) -> str:
        return DEFAULT_OPERATOR_BY_KIND.get(str(kind).strip(), "generic_operator")

    def operators_for_kind(self, kind: str, language: str) -> list[OperatorSpec]:
        normalized_kind = str(kind).strip()
        return [
            spec
            for spec in self._specs.values()
            if spec.language in {language, "*"} and spec.node_kind == normalized_kind
        ]

    def normalize_graph(self, graph: QueryPlanGraph) -> QueryPlanGraph:
        normalized_nodes: list[QueryPlanNode] = []
        for node in graph.nodes:
            operator_name = node.operator_name() or self.default_operator_for_kind(node.kind)
            properties = dict(node.properties)
            properties["operator"] = operator_name
            normalized_nodes.append(
                QueryPlanNode(
                    node_id=node.node_id,
                    kind=node.kind,
                    label=node.label,
                    operator=operator_name,
                    properties=properties,
                )
            )
        normalized_edges = [
            QueryPlanEdge(
                source_id=edge.source_id,
                target_id=edge.target_id,
                relation=edge.relation,
                required=edge.required,
                properties=dict(edge.properties),
            )
            for edge in graph.edges
        ]
        normalized_holes = [
            QueryPlanHole(
                hole_id=hole.hole_id,
                target_node_id=hole.target_node_id,
                description=hole.description,
                hole_kind=hole.hole_kind,
                status=hole.status,
                content=hole.content,
            )
            for hole in graph.holes
        ]
        return QueryPlanGraph(
            graph_id=graph.graph_id,
            language=graph.language,
            intent=graph.intent,
            nodes=normalized_nodes,
            edges=normalized_edges,
            holes=normalized_holes,
            imports=_dedupe(graph.imports),
            notes=graph.notes,
        )

    def validate_graph(self, graph: QueryPlanGraph) -> QueryPlanValidationResult:
        normalized = self.normalize_graph(graph)
        result = QueryPlanValidationResult(normalized_graph=normalized)
        node_map = normalized.node_map()
        seen_ids: set[str] = set()
        for node in normalized.nodes:
            if node.node_id in seen_ids:
                result.add_error("duplicate_node_id", "Duplicate query-plan node id.", ref=node.node_id)
            seen_ids.add(node.node_id)
            if node.kind not in QUERY_PLAN_NODE_KINDS:
                result.add_error("invalid_node_kind", f"Unsupported node kind '{node.kind}'.", ref=node.node_id)
                continue
            spec = self.get(node.operator_name(), normalized.language)
            if spec is None:
                result.add_error(
                    "unknown_operator",
                    f"Unknown operator '{node.operator_name()}' for language '{normalized.language}'.",
                    ref=node.node_id,
                )
                continue
            if spec.node_kind != node.kind:
                result.add_error(
                    "operator_kind_mismatch",
                    (
                        f"Operator '{spec.operator_id}' expects kind '{spec.node_kind}' "
                        f"but node '{node.node_id}' uses kind '{node.kind}'."
                    ),
                    ref=node.node_id,
                )
            missing_properties = [
                key for key in spec.required_properties if not str(node.properties.get(key, "")).strip()
            ]
            if missing_properties:
                result.add_error(
                    "missing_required_properties",
                    f"Node '{node.node_id}' is missing required properties: {', '.join(missing_properties)}.",
                    ref=node.node_id,
                )
            if not node.operator.strip():
                result.add_warning(
                    "implicit_operator",
                    f"Node '{node.node_id}' relied on the default operator for kind '{node.kind}'.",
                    ref=node.node_id,
                )
        for edge in normalized.edges:
            if edge.relation not in QUERY_PLAN_EDGE_RELATIONS:
                result.add_error(
                    "invalid_edge_relation",
                    f"Unsupported edge relation '{edge.relation}'.",
                    ref=f"{edge.source_id}->{edge.target_id}",
                )
                continue
            source = node_map.get(edge.source_id)
            target = node_map.get(edge.target_id)
            if source is None or target is None:
                result.add_error(
                    "dangling_edge",
                    "Edge refers to a missing source or target node.",
                    ref=f"{edge.source_id}->{edge.target_id}",
                )
                continue
            source_spec = self.get(source.operator_name(), normalized.language)
            target_spec = self.get(target.operator_name(), normalized.language)
            if source_spec and source_spec.allowed_outgoing_relations and edge.relation not in source_spec.allowed_outgoing_relations:
                result.add_error(
                    "invalid_outgoing_relation",
                    (
                        f"Operator '{source_spec.operator_id}' does not allow outgoing relation "
                        f"'{edge.relation}'."
                    ),
                    ref=f"{edge.source_id}->{edge.target_id}",
                )
            if target_spec and target_spec.allowed_incoming_relations and edge.relation not in target_spec.allowed_incoming_relations:
                result.add_error(
                    "invalid_incoming_relation",
                    (
                        f"Operator '{target_spec.operator_id}' does not allow incoming relation "
                        f"'{edge.relation}'."
                    ),
                    ref=f"{edge.source_id}->{edge.target_id}",
                )
        for hole in normalized.holes:
            if hole.hole_kind not in QUERY_PLAN_HOLE_KINDS:
                result.add_error(
                    "invalid_hole_kind",
                    f"Unsupported hole kind '{hole.hole_kind}'.",
                    ref=hole.hole_id,
                )
            if hole.target_node_id not in node_map:
                result.add_error(
                    "dangling_hole_target",
                    f"Hole '{hole.hole_id}' refers to missing node '{hole.target_node_id}'.",
                    ref=hole.hole_id,
                )
        return result

    def format_for_prompt(self, language: str, limit_per_kind: int = 4) -> str:
        lines: list[str] = []
        for kind in QUERY_PLAN_NODE_KINDS:
            specs = sorted(self.operators_for_kind(kind, language), key=lambda item: item.operator_id)
            if not specs:
                continue
            lines.append(f"{kind}:")
            for spec in specs[:limit_per_kind]:
                prop_text = ""
                if spec.required_properties:
                    prop_text = f" required={','.join(spec.required_properties)}"
                lines.append(f"- {spec.operator_id}{prop_text} :: {spec.description}")
        return "\n".join(lines)


class QueryPlanFactory:
    def __init__(self, operator_library: OperatorLibrary) -> None:
        self.operator_library = operator_library
        self.families = [
            QueryPlanFamilySpec(
                intent="allocation_guard_use",
                description="A value returned by an allocation call must be checked before dereference/use.",
                supported_languages=["cpp"],
                required_operators=[
                    "allocation_call",
                    "definition_binding",
                    "pointer_dereference",
                    "same_definition_checked_guard",
                    "select_use",
                ],
                keywords=["malloc", "calloc", "realloc", "null", "check", "use"],
            ),
            QueryPlanFamilySpec(
                intent="call_result_guard_use",
                description="A pointer- or handle-like call result must be checked before dereference/use.",
                supported_languages=["cpp"],
                required_operators=[
                    "call_result",
                    "definition_binding",
                    "pointer_dereference",
                    "non_null_guard",
                    "select_use",
                ],
                keywords=["return", "result", "null", "check", "use"],
            ),
            QueryPlanFamilySpec(
                intent="source_sink_flow",
                description="Data or taint flows from a source call to a sink argument, optionally with sanitizers.",
                supported_languages=["cpp"],
                required_operators=["taint_source_call", "taint_sink_argument", "select_use"],
                keywords=["source", "sink", "taint", "flow", "unsafe", "sanitizer"],
            ),
            QueryPlanFamilySpec(
                intent="assignment_in_condition",
                description="An assignment expression is used directly inside a conditional test context.",
                supported_languages=["cpp"],
                required_operators=["assignment_expression", "conditional_test_context", "select_use"],
                keywords=["assignment", "condition", "if", "while", "for", "logical"],
            ),
            QueryPlanFamilySpec(
                intent="related_calls_same_expression",
                description="Multiple related or stateful calls occur inside the same enclosing expression.",
                supported_languages=["cpp"],
                required_operators=["stateful_call", "same_expression_context", "select_use"],
                keywords=["same expression", "related function", "dependency", "side effect", "order"],
            ),
            QueryPlanFamilySpec(
                intent="conditional_chain_completeness",
                description="An if/else-if chain is missing its terminal else branch.",
                supported_languages=["cpp"],
                required_operators=["if_chain_with_else_if", "terminal_else_branch", "select_use"],
                keywords=["else branch", "else if", "final else", "missing else"],
            ),
            QueryPlanFamilySpec(
                intent="loop_control_scope",
                description="A for-loop control variable is drawn from a non-local scope.",
                supported_languages=["cpp"],
                required_operators=["loop_control_variable", "non_local_variable", "select_use"],
                keywords=["for loop", "non-local variable", "global variable", "control variable"],
            ),
        ]

    def format_families_for_prompt(self) -> str:
        lines: list[str] = []
        for family in self.families:
            lines.append(
                f"- {family.intent}: {family.description} "
                f"(operators: {', '.join(family.required_operators)})"
            )
        return "\n".join(lines)

    def suggest_families(self, rule: RuleSpec, api_names: list[str]) -> list[str]:
        lowered = f"{rule.title} {rule.description}".lower()
        ranked: list[str] = []
        if self._looks_like_allocation_guard_use(lowered):
            ranked.extend(["allocation_guard_use", "call_result_guard_use"])
        if self._looks_like_assignment_in_condition(lowered):
            ranked.extend(["assignment_in_condition"])
        if self._looks_like_related_calls_same_expression(lowered):
            ranked.extend(["related_calls_same_expression"])
        if self._looks_like_conditional_chain_completeness(lowered):
            ranked.extend(["conditional_chain_completeness"])
        if self._looks_like_loop_control_scope(lowered):
            ranked.extend(["loop_control_scope"])
        if self._looks_like_source_sink_flow(lowered, api_names):
            ranked.extend(["source_sink_flow"])
        if self._looks_like_call_result_guard_use(lowered, api_names):
            ranked.extend(["call_result_guard_use"])
        for family in self.families:
            if family.intent not in ranked and rule.language in family.supported_languages:
                ranked.append(family.intent)
        return _dedupe(ranked)

    def infer_graph(
        self,
        rule: RuleSpec,
        api_names: list[str],
        feedback,
        bundle,
        preferred_families: list[str] | None = None,
    ) -> QueryPlanGraph | None:
        if rule.language != "cpp":
            return None
        lowered = f"{rule.title} {rule.description}".lower()
        family_order = preferred_families or self.suggest_families(rule, api_names)
        for family in family_order:
            if family == "allocation_guard_use" and self._looks_like_allocation_guard_use(lowered):
                return self._build_allocation_guard_use_graph(rule, api_names, feedback, bundle)
            if family == "assignment_in_condition" and self._looks_like_assignment_in_condition(lowered):
                return self._build_assignment_in_condition_graph(rule, api_names, feedback, bundle)
            if family == "related_calls_same_expression" and self._looks_like_related_calls_same_expression(lowered):
                return self._build_related_calls_same_expression_graph(rule, api_names, feedback, bundle)
            if family == "conditional_chain_completeness" and self._looks_like_conditional_chain_completeness(lowered):
                return self._build_conditional_chain_completeness_graph(rule, api_names, feedback, bundle)
            if family == "loop_control_scope" and self._looks_like_loop_control_scope(lowered):
                return self._build_loop_control_scope_graph(rule, api_names, feedback, bundle)
            if family == "source_sink_flow" and self._looks_like_source_sink_flow(lowered, api_names):
                return self._build_source_sink_flow_graph(rule, api_names, feedback, bundle)
            if family == "call_result_guard_use" and self._looks_like_call_result_guard_use(lowered, api_names):
                return self._build_call_result_guard_use_graph(rule, api_names, feedback, bundle)
        if self._looks_like_allocation_guard_use(lowered):
            return self._build_allocation_guard_use_graph(rule, api_names, feedback, bundle)
        if self._looks_like_assignment_in_condition(lowered):
            return self._build_assignment_in_condition_graph(rule, api_names, feedback, bundle)
        if self._looks_like_related_calls_same_expression(lowered):
            return self._build_related_calls_same_expression_graph(rule, api_names, feedback, bundle)
        if self._looks_like_conditional_chain_completeness(lowered):
            return self._build_conditional_chain_completeness_graph(rule, api_names, feedback, bundle)
        if self._looks_like_loop_control_scope(lowered):
            return self._build_loop_control_scope_graph(rule, api_names, feedback, bundle)
        if self._looks_like_source_sink_flow(lowered, api_names):
            return self._build_source_sink_flow_graph(rule, api_names, feedback, bundle)
        if self._looks_like_call_result_guard_use(lowered, api_names):
            return self._build_call_result_guard_use_graph(rule, api_names, feedback, bundle)
        return None

    def apply_hole_fills(self, graph: QueryPlanGraph) -> QueryPlanGraph:
        node_map = graph.node_map()
        edges = list(graph.edges)
        for hole in graph.holes:
            content = hole.content.strip()
            if not content:
                continue
            directives = self._parse_hole_directives(content)
            if hole.hole_id == "sink_argument_refinement":
                target = node_map.get(hole.target_node_id)
                if target is None:
                    continue
                if "function_names" in directives:
                    target.properties["function_names"] = directives["function_names"]
                if "argument_index" in directives:
                    try:
                        target.properties["argument_index"] = int(directives["argument_index"])
                    except ValueError:
                        pass
            elif hole.hole_id == "sanitizer_refinement":
                function_names = directives.get("function_names", [])
                if not function_names:
                    continue
                sanitizer = node_map.get("flow_sanitizer")
                if sanitizer is None:
                    sanitizer = QueryPlanNode(
                        node_id="flow_sanitizer",
                        kind=QueryPlanNodeKind.SANITIZER.value,
                        label="sanitizer call",
                        operator="sanitizer_call",
                        properties={"operator": "sanitizer_call", "function_names": function_names},
                    )
                    graph.nodes.append(sanitizer)
                    node_map[sanitizer.node_id] = sanitizer
                else:
                    sanitizer.properties["function_names"] = function_names
                    sanitizer.operator = "sanitizer_call"
                    sanitizer.properties["operator"] = "sanitizer_call"
                if not any(
                    edge.source_id == "flow_sanitizer"
                    and edge.target_id == hole.target_node_id
                    and edge.relation == QueryPlanEdgeRelation.SANITIZES.value
                    for edge in edges
                ):
                    edges.append(
                        QueryPlanEdge(
                            "flow_sanitizer",
                            hole.target_node_id,
                            QueryPlanEdgeRelation.SANITIZES.value,
                            required=False,
                        )
                    )
            elif hole.hole_id == "source_function_refinement":
                target = node_map.get(hole.target_node_id)
                if target is None:
                    continue
                if "function_names" in directives:
                    target.properties["function_names"] = directives["function_names"]
            elif hole.hole_id == "related_call_refinement":
                target = node_map.get(hole.target_node_id)
                if target is None:
                    continue
                if "function_names" in directives:
                    target.properties["function_names"] = directives["function_names"]
        graph.edges = edges
        return graph

    def _parse_hole_directives(self, content: str) -> dict[str, object]:
        directives: dict[str, object] = {}
        for part in content.split(";"):
            key, sep, value = part.partition("=")
            if not sep:
                continue
            normalized_key = key.strip()
            normalized_value = value.strip()
            if not normalized_key or not normalized_value:
                continue
            if normalized_key == "function_names":
                directives[normalized_key] = _dedupe(item.strip() for item in normalized_value.split(","))
            else:
                directives[normalized_key] = normalized_value
        return directives

    def _looks_like_allocation_guard_use(self, lowered: str) -> bool:
        return (
            any(name in lowered for name in CPP_ALLOCATION_FUNCTIONS)
            and ("null" in lowered or "non-null" in lowered or "nonnull" in lowered)
            and "use" in lowered
        )

    def _looks_like_call_result_guard_use(self, lowered: str, api_names: list[str]) -> bool:
        if self._looks_like_allocation_guard_use(lowered):
            return False
        non_alloc_names = [name for name in api_names if name not in CPP_ALLOCATION_FUNCTIONS]
        return bool(non_alloc_names) and ("null" in lowered or "non-null" in lowered or "nonnull" in lowered) and "use" in lowered

    def _looks_like_source_sink_flow(self, lowered: str, api_names: list[str]) -> bool:
        names = {name.lower() for name in api_names}
        has_source_name = any(name in names or name in lowered for name in CPP_COMMON_SOURCE_FUNCTIONS)
        has_sink_name = any(name in names or name in lowered for name in CPP_COMMON_SINK_FUNCTIONS)
        source_sink_words = ("source" in lowered and "sink" in lowered) or "taint" in lowered or "flow" in lowered
        dangerous_words = any(word in lowered for word in ("unsafe", "dangerous", "untrusted", "command"))
        return (has_source_name and has_sink_name) or (source_sink_words and dangerous_words)

    def _looks_like_assignment_in_condition(self, lowered: str) -> bool:
        assignment_words = "assignment" in lowered or "assign" in lowered
        condition_words = "condition" in lowered or "logical expression" in lowered or "conditional" in lowered
        branch_words = any(word in lowered for word in ("if", "while", "for"))
        comparison_words = "comparison operator" in lowered or "==" in lowered
        return assignment_words and (condition_words or branch_words or comparison_words)

    def _looks_like_related_calls_same_expression(self, lowered: str) -> bool:
        expression_words = "same expression" in lowered or "same-expression" in lowered
        related_words = "related function" in lowered or "data dependency" in lowered or "undefined behavior" in lowered
        call_words = "call" in lowered or "function" in lowered
        return call_words and (expression_words or related_words)

    def _looks_like_conditional_chain_completeness(self, lowered: str) -> bool:
        chain_words = ("else if" in lowered or "else branch" in lowered or "final else" in lowered)
        missing_words = (
            "missing" in lowered
            or "omit" in lowered
            or "prohibit" in lowered
            or "must be included" in lowered
            or "must include" in lowered
            or "include a final else" in lowered
        )
        return chain_words and missing_words

    def _looks_like_loop_control_scope(self, lowered: str) -> bool:
        loop_words = ("for loop" in lowered or "loop control" in lowered or "control variable" in lowered)
        scope_words = ("non-local" in lowered or "global variable" in lowered or "external variable" in lowered)
        return loop_words and scope_words

    def _candidate_names(
        self,
        api_names: list[str],
        allowed: Iterable[str] | None = None,
        excluded: Iterable[str] | None = None,
        fallback: Iterable[str] = (),
    ) -> list[str]:
        allowed_set = {item.lower() for item in allowed} if allowed is not None else None
        excluded_set = {item.lower() for item in excluded} if excluded is not None else set()
        selected: list[str] = []
        for name in api_names:
            lowered = name.lower()
            if lowered in excluded_set:
                continue
            if allowed_set is not None and lowered not in allowed_set:
                continue
            selected.append(lowered)
        if selected:
            return _dedupe(selected)
        fallback_names = [str(item).lower() for item in fallback if str(item).strip()]
        return _dedupe(fallback_names)

    def _notes(self, base: str, feedback, bundle) -> str:
        notes = base
        diagnosis_labels = getattr(feedback, "diagnosis_labels", None) or []
        if diagnosis_labels:
            notes += f"; feedback={','.join(diagnosis_labels[:4])}"
        if getattr(bundle, "meta_operations", None):
            notes += "; retrieval-backed operator selection"
        return notes

    def _build_allocation_guard_use_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        source_names = self._candidate_names(
            api_names=api_names,
            allowed=CPP_ALLOCATION_FUNCTIONS,
            fallback=CPP_ALLOCATION_FUNCTIONS,
        )
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="allocation_guard_use",
            imports=[
                "cpp",
                "semmle.code.cpp.controlflow.DefinitionsAndUses",
                "semmle.code.cpp.controlflow.Dereferenced",
                "semmle.code.cpp.controlflow.Dominance",
                "semmle.code.cpp.controlflow.Nullness",
                "semmle.code.cpp.dataflow.DataFlow",
            ],
            nodes=[
                QueryPlanNode("source_alloc", QueryPlanNodeKind.SOURCE.value, "allocation call source", "allocation_call", {"operator": "allocation_call", "function_names": source_names}),
                QueryPlanNode("binding_pointer", QueryPlanNodeKind.BINDING.value, "allocated pointer binding", "definition_binding", {"operator": "definition_binding", "same_definition_required": True}),
                QueryPlanNode("use_local", QueryPlanNodeKind.USE.value, "local pointer dereference use", "pointer_dereference", {"operator": "pointer_dereference", "scope": "local"}),
                QueryPlanNode("use_nonlocal", QueryPlanNodeKind.USE.value, "nonlocal pointer dereference use", "pointer_dereference", {"operator": "pointer_dereference", "scope": "nonlocal"}),
                QueryPlanNode("guard_same_def", QueryPlanNodeKind.GUARD.value, "same-definition checked guard", "same_definition_checked_guard", {"operator": "same_definition_checked_guard"}),
                QueryPlanNode("guard_bool_alias", QueryPlanNodeKind.GUARD.value, "boolean alias guard", "bool_alias_guard", {"operator": "bool_alias_guard"}),
                QueryPlanNode("report_use", QueryPlanNodeKind.SELECT.value, "report dereference use", "select_use", {"operator": "select_use", "message": _normalize_message(rule.description)}),
            ],
            edges=[
                QueryPlanEdge("source_alloc", "binding_pointer", QueryPlanEdgeRelation.BINDS_TO.value),
                QueryPlanEdge("binding_pointer", "use_local", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("guard_same_def", "use_local", QueryPlanEdgeRelation.GUARDS.value),
                QueryPlanEdge("guard_bool_alias", "use_local", QueryPlanEdgeRelation.GUARDS.value),
                QueryPlanEdge("source_alloc", "use_nonlocal", QueryPlanEdgeRelation.FLOWS_TO.value, required=False),
                QueryPlanEdge("report_use", "use_local", QueryPlanEdgeRelation.REPORTS_ON.value, required=False),
                QueryPlanEdge("report_use", "use_nonlocal", QueryPlanEdgeRelation.REPORTS_ON.value, required=False),
            ],
            holes=[
                QueryPlanHole(
                    hole_id="bool_alias_refinement",
                    target_node_id="guard_bool_alias",
                    description=(
                        "Optional extra QL disjunct for boolean aliases of pointer validity. "
                        "Use existing vars b, assigned, checked, boolUse, ifs, use. "
                        "Return only the inner boolean condition, no predicate wrapper."
                    ),
                    hole_kind=QueryPlanHoleKind.PREDICATE_DISJUNCT.value,
                    status="open",
                )
            ],
            notes=self._notes("allocation->use with non-null guard operators", feedback, bundle),
        )

    def _build_call_result_guard_use_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        source_names = self._candidate_names(
            api_names=api_names,
            excluded=CPP_ALLOCATION_FUNCTIONS,
            fallback=("fopen", "tmpfile"),
        )
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="call_result_guard_use",
            imports=[
                "cpp",
                "semmle.code.cpp.controlflow.DefinitionsAndUses",
                "semmle.code.cpp.controlflow.Dereferenced",
                "semmle.code.cpp.controlflow.Dominance",
                "semmle.code.cpp.controlflow.Nullness",
                "semmle.code.cpp.dataflow.DataFlow",
            ],
            nodes=[
                QueryPlanNode("source_call", QueryPlanNodeKind.SOURCE.value, "call result source", "call_result", {"operator": "call_result", "function_names": source_names}),
                QueryPlanNode("binding_value", QueryPlanNodeKind.BINDING.value, "call result binding", "definition_binding", {"operator": "definition_binding", "same_definition_required": True}),
                QueryPlanNode("use_local", QueryPlanNodeKind.USE.value, "local dereference use", "pointer_dereference", {"operator": "pointer_dereference", "scope": "local"}),
                QueryPlanNode("use_nonlocal", QueryPlanNodeKind.USE.value, "nonlocal dereference use", "pointer_dereference", {"operator": "pointer_dereference", "scope": "nonlocal"}),
                QueryPlanNode("guard_non_null", QueryPlanNodeKind.GUARD.value, "non-null guard", "non_null_guard", {"operator": "non_null_guard"}),
                QueryPlanNode("guard_bool_alias", QueryPlanNodeKind.GUARD.value, "boolean alias guard", "bool_alias_guard", {"operator": "bool_alias_guard"}),
                QueryPlanNode("report_use", QueryPlanNodeKind.SELECT.value, "report dereference use", "select_use", {"operator": "select_use", "message": _normalize_message(rule.description)}),
            ],
            edges=[
                QueryPlanEdge("source_call", "binding_value", QueryPlanEdgeRelation.BINDS_TO.value),
                QueryPlanEdge("binding_value", "use_local", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("guard_non_null", "use_local", QueryPlanEdgeRelation.GUARDS.value),
                QueryPlanEdge("guard_bool_alias", "use_local", QueryPlanEdgeRelation.GUARDS.value),
                QueryPlanEdge("source_call", "use_nonlocal", QueryPlanEdgeRelation.FLOWS_TO.value, required=False),
                QueryPlanEdge("report_use", "use_local", QueryPlanEdgeRelation.REPORTS_ON.value, required=False),
                QueryPlanEdge("report_use", "use_nonlocal", QueryPlanEdgeRelation.REPORTS_ON.value, required=False),
            ],
            holes=[
                QueryPlanHole(
                    hole_id="generic_guard_refinement",
                    target_node_id="guard_bool_alias",
                    description=(
                        "Optional extra guard disjunct for alias-based checks of the call result. "
                        "Return only a local boolean condition snippet."
                    ),
                    hole_kind=QueryPlanHoleKind.PREDICATE_DISJUNCT.value,
                    status="open",
                )
            ],
            notes=self._notes("call-result->use with non-null guard operators", feedback, bundle),
        )

    def _build_assignment_in_condition_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="assignment_in_condition",
            imports=["cpp"],
            nodes=[
                QueryPlanNode(
                    "assignment_expr",
                    QueryPlanNodeKind.SOURCE.value,
                    "assignment expression",
                    "assignment_expression",
                    {"operator": "assignment_expression"},
                ),
                QueryPlanNode(
                    "condition_context",
                    QueryPlanNodeKind.SINK.value,
                    "conditional test context",
                    "conditional_test_context",
                    {"operator": "conditional_test_context", "contexts": ["if", "while", "do", "for"]},
                ),
                QueryPlanNode(
                    "report_assignment",
                    QueryPlanNodeKind.SELECT.value,
                    "report conditional assignment",
                    "select_use",
                    {"operator": "select_use", "message": _normalize_message(rule.description)},
                ),
            ],
            edges=[
                QueryPlanEdge("assignment_expr", "condition_context", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("report_assignment", "condition_context", QueryPlanEdgeRelation.REPORTS_ON.value),
            ],
            notes=self._notes("assignment expression used in conditional context", feedback, bundle),
        )

    def _build_related_calls_same_expression_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        call_names = self._candidate_names(api_names=api_names, fallback=())
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="related_calls_same_expression",
            imports=["cpp"],
            nodes=[
                QueryPlanNode(
                    "related_call",
                    QueryPlanNodeKind.SOURCE.value,
                    "related or stateful function call",
                    "stateful_call",
                    {"operator": "stateful_call", "function_names": call_names},
                ),
                QueryPlanNode(
                    "shared_expression",
                    QueryPlanNodeKind.SINK.value,
                    "shared enclosing expression",
                    "same_expression_context",
                    {"operator": "same_expression_context"},
                ),
                QueryPlanNode(
                    "report_expression",
                    QueryPlanNodeKind.SELECT.value,
                    "report shared expression",
                    "select_use",
                    {"operator": "select_use", "message": _normalize_message(rule.description)},
                ),
            ],
            edges=[
                QueryPlanEdge("related_call", "shared_expression", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("report_expression", "shared_expression", QueryPlanEdgeRelation.REPORTS_ON.value),
            ],
            holes=[
                QueryPlanHole(
                    hole_id="related_call_refinement",
                    target_node_id="related_call",
                    description=(
                        "Optional function-name refinement. Return directives like "
                        "'function_names=inc,square' if the retrieved examples identify specific calls."
                    ),
                    hole_kind=QueryPlanHoleKind.SOURCE_REFINEMENT.value,
                    status="open",
                )
            ],
            notes=self._notes("related calls in same expression", feedback, bundle),
        )

    def _build_conditional_chain_completeness_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="conditional_chain_completeness",
            imports=["cpp"],
            nodes=[
                QueryPlanNode(
                    "if_chain",
                    QueryPlanNodeKind.SOURCE.value,
                    "if/else-if chain",
                    "if_chain_with_else_if",
                    {"operator": "if_chain_with_else_if"},
                ),
                QueryPlanNode(
                    "terminal_else",
                    QueryPlanNodeKind.SINK.value,
                    "terminal else branch",
                    "terminal_else_branch",
                    {"operator": "terminal_else_branch"},
                ),
                QueryPlanNode(
                    "report_missing_else",
                    QueryPlanNodeKind.SELECT.value,
                    "report missing terminal else",
                    "select_use",
                    {"operator": "select_use", "message": _normalize_message(rule.description)},
                ),
            ],
            edges=[
                QueryPlanEdge("if_chain", "terminal_else", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("report_missing_else", "terminal_else", QueryPlanEdgeRelation.REPORTS_ON.value),
            ],
            notes=self._notes("if/else-if chain requires terminal else branch", feedback, bundle),
        )

    def _build_loop_control_scope_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="loop_control_scope",
            imports=["cpp"],
            nodes=[
                QueryPlanNode(
                    "loop_control",
                    QueryPlanNodeKind.SOURCE.value,
                    "for-loop control variable",
                    "loop_control_variable",
                    {"operator": "loop_control_variable"},
                ),
                QueryPlanNode(
                    "non_local_scope",
                    QueryPlanNodeKind.SINK.value,
                    "non-local variable scope",
                    "non_local_variable",
                    {"operator": "non_local_variable"},
                ),
                QueryPlanNode(
                    "report_non_local_control",
                    QueryPlanNodeKind.SELECT.value,
                    "report non-local loop control variable",
                    "select_use",
                    {"operator": "select_use", "message": _normalize_message(rule.description)},
                ),
            ],
            edges=[
                QueryPlanEdge("loop_control", "non_local_scope", QueryPlanEdgeRelation.FLOWS_TO.value),
                QueryPlanEdge("report_non_local_control", "non_local_scope", QueryPlanEdgeRelation.REPORTS_ON.value),
            ],
            notes=self._notes("for-loop control variable should remain local to the loop scope", feedback, bundle),
        )

    def _build_source_sink_flow_graph(self, rule: RuleSpec, api_names: list[str], feedback, bundle) -> QueryPlanGraph:
        source_names = self._candidate_names(
            api_names=api_names,
            allowed=CPP_COMMON_SOURCE_FUNCTIONS,
            fallback=("getenv",),
        )
        sink_names = self._candidate_names(
            api_names=api_names,
            allowed=CPP_COMMON_SINK_FUNCTIONS,
            fallback=("strcpy",),
        )
        sanitizer_names = self._candidate_names(
            api_names=api_names,
            allowed=CPP_COMMON_SANITIZERS,
            fallback=(),
        )
        nodes = [
            QueryPlanNode("flow_source", QueryPlanNodeKind.SOURCE.value, "taint source call", "taint_source_call", {"operator": "taint_source_call", "function_names": source_names}),
            QueryPlanNode("flow_sink", QueryPlanNodeKind.SINK.value, "taint sink argument", "taint_sink_argument", {"operator": "taint_sink_argument", "function_names": sink_names, "argument_index": 0}),
            QueryPlanNode("report_sink", QueryPlanNodeKind.SELECT.value, "report sink argument", "select_use", {"operator": "select_use", "message": _normalize_message(rule.description)}),
        ]
        edges = [
            QueryPlanEdge("flow_source", "flow_sink", QueryPlanEdgeRelation.FLOWS_TO.value),
            QueryPlanEdge("report_sink", "flow_sink", QueryPlanEdgeRelation.REPORTS_ON.value),
        ]
        holes: list[QueryPlanHole] = []
        holes.append(
            QueryPlanHole(
                hole_id="sink_argument_refinement",
                target_node_id="flow_sink",
                description=(
                    "Optional sink refinement. Return directives like "
                    "'function_names=strcpy,sprintf; argument_index=0' or 'argument_index=1'."
                ),
                hole_kind=QueryPlanHoleKind.RELATION_REFINEMENT.value,
                status="open",
            )
        )
        if sanitizer_names:
            nodes.append(
                QueryPlanNode(
                    "flow_sanitizer",
                    QueryPlanNodeKind.SANITIZER.value,
                    "sanitizer call",
                    "sanitizer_call",
                    {"operator": "sanitizer_call", "function_names": sanitizer_names},
                )
            )
            edges.append(QueryPlanEdge("flow_sanitizer", "flow_sink", QueryPlanEdgeRelation.SANITIZES.value, required=False))
        else:
            holes.append(
                QueryPlanHole(
                    hole_id="sanitizer_refinement",
                    target_node_id="flow_sink",
                    description=(
                        "Optional sanitizer refinement. Return directives like "
                        "'function_names=strlen,strnlen' when known sanitizer calls should be inserted."
                    ),
                    hole_kind=QueryPlanHoleKind.RELATION_REFINEMENT.value,
                    status="open",
                )
            )
        return QueryPlanGraph(
            graph_id=f"{_safe_rule_id(rule.rule_id)}-graph",
            language=rule.language,
            intent="source_sink_flow",
            imports=["cpp", "semmle.code.cpp.dataflow.DataFlow"],
            nodes=nodes,
            edges=edges,
            holes=holes,
            notes=self._notes("source->sink flow operators", feedback, bundle),
        )


def build_default_operator_library(language: str = "cpp") -> OperatorLibrary:
    specs = [
        OperatorSpec(
            operator_id="source_observation",
            language="*",
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Generic rule source observation.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.BINDS_TO.value,
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "source"],
        ),
        OperatorSpec(
            operator_id="sink_observation",
            language="*",
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Generic sink observation.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "sink"],
        ),
        OperatorSpec(
            operator_id="value_binding",
            language="*",
            node_kind=QueryPlanNodeKind.BINDING.value,
            description="Generic value or definition binding.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.BINDS_TO.value,
                QueryPlanEdgeRelation.FLOWS_TO.value,
            ],
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.REFINES.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "binding"],
        ),
        OperatorSpec(
            operator_id="data_use",
            language="*",
            node_kind=QueryPlanNodeKind.USE.value,
            description="Generic value use or observation site.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.SANITIZES.value,
                QueryPlanEdgeRelation.DOMINATES.value,
                QueryPlanEdgeRelation.POST_DOMINATES.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["generic", "use"],
        ),
        OperatorSpec(
            operator_id="control_guard",
            language="*",
            node_kind=QueryPlanNodeKind.GUARD.value,
            description="Generic guard or path condition.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.DOMINATES.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "guard"],
        ),
        OperatorSpec(
            operator_id="sanitizer_filter",
            language="*",
            node_kind=QueryPlanNodeKind.SANITIZER.value,
            description="Generic sanitizer or blocking condition.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.SANITIZES.value,
                QueryPlanEdgeRelation.GUARDS.value,
            ],
            tags=["generic", "sanitizer"],
        ),
        OperatorSpec(
            operator_id="state_transition",
            language="*",
            node_kind=QueryPlanNodeKind.STATE.value,
            description="Generic state or protocol transition.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.UPDATES_STATE.value,
                QueryPlanEdgeRelation.VIOLATES.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.UPDATES_STATE.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "state"],
        ),
        OperatorSpec(
            operator_id="report_finding",
            language="*",
            node_kind=QueryPlanNodeKind.REPORT.value,
            description="Generic report node.",
            allowed_outgoing_relations=[QueryPlanEdgeRelation.REPORTS_ON.value],
            tags=["generic", "report"],
        ),
        OperatorSpec(
            operator_id="select_use",
            language="*",
            node_kind=QueryPlanNodeKind.SELECT.value,
            description="Generic select/report over use site.",
            required_properties=["message"],
            allowed_outgoing_relations=[QueryPlanEdgeRelation.REPORTS_ON.value],
            tags=["generic", "select"],
        ),
        OperatorSpec(
            operator_id="data_transform",
            language="*",
            node_kind=QueryPlanNodeKind.TRANSFORM.value,
            description="Generic intermediate data transform.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.BINDS_TO.value,
            ],
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.DEPENDS_ON.value,
            ],
            tags=["generic", "transform"],
        ),
        OperatorSpec(
            operator_id="generic_operator",
            language="*",
            node_kind=QueryPlanNodeKind.GENERIC.value,
            description="Fallback operator for generic graph nodes.",
            allowed_incoming_relations=list(QUERY_PLAN_EDGE_RELATIONS),
            allowed_outgoing_relations=list(QUERY_PLAN_EDGE_RELATIONS),
            tags=["generic"],
        ),
        OperatorSpec(
            operator_id="call_result",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Function or method result treated as a rule source.",
            optional_properties=["function_names"],
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.BINDS_TO.value,
                QueryPlanEdgeRelation.FLOWS_TO.value,
            ],
            tags=["call", "result", "source"],
        ),
        OperatorSpec(
            operator_id="allocation_call",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Heap-allocation call result such as malloc/calloc/realloc.",
            required_properties=["function_names"],
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.BINDS_TO.value,
                QueryPlanEdgeRelation.FLOWS_TO.value,
            ],
            tags=["allocation", "source"],
        ),
        OperatorSpec(
            operator_id="definition_binding",
            language=language,
            node_kind=QueryPlanNodeKind.BINDING.value,
            description="Binding from a source expression into a concrete definition or variable.",
            optional_properties=["same_definition_required"],
            allowed_incoming_relations=[QueryPlanEdgeRelation.BINDS_TO.value],
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["definition", "binding"],
        ),
        OperatorSpec(
            operator_id="pointer_dereference",
            language=language,
            node_kind=QueryPlanNodeKind.USE.value,
            description="Pointer dereference use site.",
            optional_properties=["scope"],
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["pointer", "dereference", "use"],
        ),
        OperatorSpec(
            operator_id="function_argument_use",
            language=language,
            node_kind=QueryPlanNodeKind.USE.value,
            description="Function argument use site.",
            optional_properties=["callee_names"],
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["call", "argument", "use"],
        ),
        OperatorSpec(
            operator_id="same_definition_checked_guard",
            language=language,
            node_kind=QueryPlanNodeKind.GUARD.value,
            description="Guard that checks the same definition before the use site.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.DOMINATES.value,
            ],
            tags=["guard", "definition", "nonnull"],
        ),
        OperatorSpec(
            operator_id="bool_alias_guard",
            language=language,
            node_kind=QueryPlanNodeKind.GUARD.value,
            description="Guard mediated by a boolean alias of pointer validity.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.DOMINATES.value,
            ],
            tags=["guard", "bool-alias"],
        ),
        OperatorSpec(
            operator_id="non_null_guard",
            language=language,
            node_kind=QueryPlanNodeKind.GUARD.value,
            description="Direct non-null validity guard.",
            allowed_outgoing_relations=[
                QueryPlanEdgeRelation.GUARDS.value,
                QueryPlanEdgeRelation.DOMINATES.value,
            ],
            tags=["guard", "nonnull"],
        ),
        OperatorSpec(
            operator_id="taint_source_call",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Source call that introduces attacker- or externally-controlled data.",
            required_properties=["function_names"],
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["taint", "source", "call"],
        ),
        OperatorSpec(
            operator_id="taint_sink_argument",
            language=language,
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Sink argument that should not receive unsafe data.",
            required_properties=["function_names"],
            optional_properties=["argument_index"],
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.SANITIZES.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["taint", "sink", "argument"],
        ),
        OperatorSpec(
            operator_id="sanitizer_call",
            language=language,
            node_kind=QueryPlanNodeKind.SANITIZER.value,
            description="Sanitizer call that blocks or validates unsafe data before the sink.",
            required_properties=["function_names"],
            allowed_outgoing_relations=[QueryPlanEdgeRelation.SANITIZES.value],
            tags=["sanitizer", "call"],
        ),
        OperatorSpec(
            operator_id="assignment_expression",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Assignment expression used as an AST source observation.",
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["syntax", "assignment"],
        ),
        OperatorSpec(
            operator_id="conditional_test_context",
            language=language,
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Conditional test context such as if/while/do/for condition.",
            optional_properties=["contexts"],
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["syntax", "condition"],
        ),
        OperatorSpec(
            operator_id="stateful_call",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Function call whose side effect or mutable argument makes evaluation order relevant.",
            optional_properties=["function_names"],
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["call", "side-effect", "stateful"],
        ),
        OperatorSpec(
            operator_id="same_expression_context",
            language=language,
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Shared enclosing expression that contains multiple related calls.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["expression", "context"],
        ),
        OperatorSpec(
            operator_id="if_chain_with_else_if",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="If statement that starts an if/else-if chain.",
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["syntax", "if-chain"],
        ),
        OperatorSpec(
            operator_id="terminal_else_branch",
            language=language,
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Terminal else branch required by an if/else-if chain.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["syntax", "else-branch"],
        ),
        OperatorSpec(
            operator_id="loop_control_variable",
            language=language,
            node_kind=QueryPlanNodeKind.SOURCE.value,
            description="Variable used to control a for-loop through its initialization or condition.",
            allowed_outgoing_relations=[QueryPlanEdgeRelation.FLOWS_TO.value],
            tags=["syntax", "for-loop", "variable"],
        ),
        OperatorSpec(
            operator_id="non_local_variable",
            language=language,
            node_kind=QueryPlanNodeKind.SINK.value,
            description="Variable scope outside the current local function/block scope.",
            allowed_incoming_relations=[
                QueryPlanEdgeRelation.FLOWS_TO.value,
                QueryPlanEdgeRelation.REPORTS_ON.value,
            ],
            tags=["scope", "non-local"],
        ),
    ]
    return OperatorLibrary(specs)


class QueryPlanCompiler:
    def __init__(self, operator_library: OperatorLibrary) -> None:
        self.operator_library = operator_library

    def compile(self, graph: QueryPlanGraph, rule: RuleSpec) -> QueryPlanCompileResult:
        validation = self.operator_library.validate_graph(graph)
        normalized = validation.normalized_graph
        if not validation.is_valid:
            return QueryPlanCompileResult(query_text="", normalized_graph=normalized, validation=validation)
        if normalized.language != "cpp":
            validation.add_warning(
                "unsupported_language",
                f"No query-plan compiler is registered for language '{normalized.language}'.",
                ref=normalized.graph_id,
            )
            return QueryPlanCompileResult(query_text="", normalized_graph=normalized, validation=validation)
        if self._supports_cpp_allocation_guard_use(normalized):
            query_text = self._compile_cpp_allocation_guard_use(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_allocation_guard_use",
            )
        if self._supports_cpp_call_result_guard_use(normalized):
            query_text = self._compile_cpp_call_result_guard_use(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_call_result_guard_use",
            )
        if self._supports_cpp_source_sink_flow(normalized):
            query_text = self._compile_cpp_source_sink_flow(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_source_sink_flow",
            )
        if self._supports_cpp_assignment_in_condition(normalized):
            query_text = self._compile_cpp_assignment_in_condition(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_assignment_in_condition",
            )
        if self._supports_cpp_related_calls_same_expression(normalized):
            query_text = self._compile_cpp_related_calls_same_expression(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_related_calls_same_expression",
            )
        if self._supports_cpp_conditional_chain_completeness(normalized):
            query_text = self._compile_cpp_conditional_chain_completeness(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_conditional_chain_completeness",
            )
        if self._supports_cpp_loop_control_scope(normalized):
            query_text = self._compile_cpp_loop_control_scope(normalized, rule)
            return QueryPlanCompileResult(
                query_text=query_text,
                normalized_graph=normalized,
                validation=validation,
                compiler_name="cpp_loop_control_scope",
            )
        validation.add_warning(
            "unsupported_graph_shape",
            "The current query-plan compiler could not map this graph to a supported backend family.",
            ref=normalized.graph_id,
        )
        return QueryPlanCompileResult(query_text="", normalized_graph=normalized, validation=validation)

    def _supports_cpp_allocation_guard_use(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "allocation_call" in operators
        has_use = "pointer_dereference" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_use and has_report

    def _supports_cpp_call_result_guard_use(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "call_result" in operators
        has_use = "pointer_dereference" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_use and has_report

    def _supports_cpp_source_sink_flow(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        return "taint_source_call" in operators and "taint_sink_argument" in operators

    def _supports_cpp_assignment_in_condition(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "assignment_expression" in operators
        has_sink = "conditional_test_context" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_sink and has_report

    def _supports_cpp_related_calls_same_expression(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "stateful_call" in operators
        has_sink = "same_expression_context" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_sink and has_report

    def _supports_cpp_conditional_chain_completeness(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "if_chain_with_else_if" in operators
        has_sink = "terminal_else_branch" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_sink and has_report

    def _supports_cpp_loop_control_scope(self, graph: QueryPlanGraph) -> bool:
        operators = {node.operator_name() for node in graph.nodes}
        has_source = "loop_control_variable" in operators
        has_sink = "non_local_variable" in operators
        has_report = any(
            node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}
            and node.operator_name() in {"select_use", "report_finding"}
            for node in graph.nodes
        )
        return has_source and has_sink and has_report

    def _compile_cpp_allocation_guard_use(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        source_node = self._first_node(graph, QueryPlanNodeKind.SOURCE.value, "allocation_call")
        source_names = [
            str(name).strip()
            for name in source_node.properties.get("function_names", [])
            if str(name).strip()
        ] if source_node else []
        if not source_names:
            source_names = list(CPP_ALLOCATION_FUNCTIONS)
        source_predicate_lines = [f'    fc.getTarget().hasGlobalOrStdName("{name}")' for name in source_names[:8]]
        source_predicate = " or\n".join(source_predicate_lines) or '    fc.getTarget().hasGlobalOrStdName("malloc")'
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "Potential unchecked use of dynamically allocated pointer."
        include_same_def_guard = self._has_operator(graph, QueryPlanNodeKind.GUARD.value, "same_definition_checked_guard")
        include_bool_alias_guard = self._has_operator(graph, QueryPlanNodeKind.GUARD.value, "bool_alias_guard")
        include_nonlocal_use = self._has_nonlocal_use(graph)
        bool_alias_extra = self._hole_content(graph, "bool_alias_refinement")
        bool_alias_extra_block = ""
        if bool_alias_extra:
            cleaned = bool_alias_extra.strip()
            bool_alias_extra_block = f"\n    or (\n      {cleaned}\n    )"
        imports = _dedupe(
            [
                "cpp",
                "semmle.code.cpp.controlflow.DefinitionsAndUses",
                "semmle.code.cpp.controlflow.Dereferenced",
                "semmle.code.cpp.controlflow.Dominance",
                "semmle.code.cpp.controlflow.Nullness",
                "semmle.code.cpp.dataflow.DataFlow",
                *graph.imports,
            ]
        )
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate isTargetAlloc(Expr e) {\n"
            "  exists(AllocationExpr a, FunctionCall fc |\n"
            "    a = e and\n"
            "    fc = a and\n"
            "    (\n"
            f"{source_predicate}\n"
            "    )\n"
            "  )\n"
            "}\n\n"
        )
        if include_same_def_guard:
            query_text += (
                "predicate sameDefCheckedGuard(SemanticStackVariable v, Expr alloc, VariableAccess use) {\n"
                "  exists(VariableAccess checked |\n"
                "    definitionUsePair(v, alloc, checked) and\n"
                "    dominates(checked, use) and\n"
                "    checkedValid(v, use)\n"
                "  )\n"
                "}\n\n"
            )
        if include_bool_alias_guard:
            query_text += (
                "predicate boolAliasGuard(SemanticStackVariable v, Expr alloc, VariableAccess use) {\n"
                "  exists(LocalVariable b, Expr assigned, VariableAccess checked, VariableAccess boolUse, IfStmt ifs |\n"
                "    b.getAnAssignedValue() = assigned and\n"
                "    definitionUsePair(v, alloc, checked) and\n"
                "    assigned.getAChild*() = checked and\n"
                "    boolUse.getTarget() = b and\n"
                "    ifs.getCondition().getAChild*() = boolUse and\n"
                "    ifs.getThen().getAChild*() = use and\n"
                "    dominates(ifs.getCondition(), use)"
                f"{bool_alias_extra_block}\n"
                "  )\n"
                "}\n\n"
            )
        query_text += (
            "predicate localUncheckedUse(Expr alloc, VariableAccess use) {\n"
            "  exists(SemanticStackVariable v |\n"
            "    definitionUsePair(v, alloc, use) and\n"
            "    isTargetAlloc(alloc) and\n"
            "    dereferenced(use)\n"
        )
        if include_same_def_guard:
            query_text += "    and not sameDefCheckedGuard(v, alloc, use)\n"
        if include_bool_alias_guard:
            query_text += "    and not boolAliasGuard(v, alloc, use)\n"
        query_text += "  )\n}\n\n"
        if include_nonlocal_use:
            query_text += (
                "predicate nonLocalUncheckedUse(Expr alloc, Expr use) {\n"
                "  isTargetAlloc(alloc) and\n"
                "  DataFlow::localExprFlow(alloc, use) and\n"
                "  dereferenced(use) and\n"
                "  not exists(SemanticStackVariable v, VariableAccess localUse |\n"
                "    localUse = use and definitionUsePair(v, alloc, localUse)\n"
                "  )\n"
                "}\n\n"
            )
        query_text += "from Expr alloc, Expr use\nwhere localUncheckedUse(alloc, use)"
        if include_nonlocal_use:
            query_text += " or nonLocalUncheckedUse(alloc, use)"
        query_text += f'\nselect use, "{message.replace(chr(34), chr(39))}"\n'
        return query_text

    def _compile_cpp_call_result_guard_use(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        source_node = self._first_node(graph, QueryPlanNodeKind.SOURCE.value, "call_result")
        source_names = [
            str(name).strip()
            for name in source_node.properties.get("function_names", [])
            if str(name).strip()
        ] if source_node else []
        if not source_names:
            source_names = ["fopen"]
        source_predicate_lines = [f'    fc.getTarget().hasGlobalOrStdName("{name}")' for name in source_names[:8]]
        source_predicate = " or\n".join(source_predicate_lines) or '    fc.getTarget().hasGlobalOrStdName("fopen")'
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "Potential unchecked use of a call result."
        include_non_null_guard = self._has_operator(graph, QueryPlanNodeKind.GUARD.value, "non_null_guard")
        include_bool_alias_guard = self._has_operator(graph, QueryPlanNodeKind.GUARD.value, "bool_alias_guard")
        include_nonlocal_use = self._has_nonlocal_use(graph)
        generic_guard_extra = self._hole_content(graph, "generic_guard_refinement")
        generic_guard_extra_block = ""
        if generic_guard_extra:
            generic_guard_extra_block = f"\n    or (\n      {generic_guard_extra.strip()}\n    )"
        imports = _dedupe(
            [
                "cpp",
                "semmle.code.cpp.controlflow.DefinitionsAndUses",
                "semmle.code.cpp.controlflow.Dereferenced",
                "semmle.code.cpp.controlflow.Dominance",
                "semmle.code.cpp.controlflow.Nullness",
                "semmle.code.cpp.dataflow.DataFlow",
                *graph.imports,
            ]
        )
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate isTargetCallResult(Expr e) {\n"
            "  exists(FunctionCall fc |\n"
            "    e = fc and\n"
            "    (\n"
            f"{source_predicate}\n"
            "    )\n"
            "  )\n"
            "}\n\n"
        )
        if include_non_null_guard:
            query_text += (
                "predicate directNonNullGuard(SemanticStackVariable v, Expr result, VariableAccess use) {\n"
                "  exists(VariableAccess checked |\n"
                "    definitionUsePair(v, result, checked) and\n"
                "    dominates(checked, use) and\n"
                "    checkedValid(v, use)\n"
                "  )\n"
                "}\n\n"
            )
        if include_bool_alias_guard:
            query_text += (
                "predicate boolAliasGuard(SemanticStackVariable v, Expr result, VariableAccess use) {\n"
                "  exists(LocalVariable b, Expr assigned, VariableAccess checked, VariableAccess boolUse, IfStmt ifs |\n"
                "    b.getAnAssignedValue() = assigned and\n"
                "    definitionUsePair(v, result, checked) and\n"
                "    assigned.getAChild*() = checked and\n"
                "    boolUse.getTarget() = b and\n"
                "    ifs.getCondition().getAChild*() = boolUse and\n"
                "    ifs.getThen().getAChild*() = use and\n"
                "    dominates(ifs.getCondition(), use)"
                f"{generic_guard_extra_block}\n"
                "  )\n"
                "}\n\n"
            )
        query_text += (
            "predicate localUncheckedUse(Expr result, VariableAccess use) {\n"
            "  exists(SemanticStackVariable v |\n"
            "    definitionUsePair(v, result, use) and\n"
            "    isTargetCallResult(result) and\n"
            "    dereferenced(use)\n"
        )
        if include_non_null_guard:
            query_text += "    and not directNonNullGuard(v, result, use)\n"
        if include_bool_alias_guard:
            query_text += "    and not boolAliasGuard(v, result, use)\n"
        query_text += "  )\n}\n\n"
        if include_nonlocal_use:
            query_text += (
                "predicate nonLocalUncheckedUse(Expr result, Expr use) {\n"
                "  isTargetCallResult(result) and\n"
                "  DataFlow::localExprFlow(result, use) and\n"
                "  dereferenced(use) and\n"
                "  not exists(SemanticStackVariable v, VariableAccess localUse |\n"
                "    localUse = use and definitionUsePair(v, result, localUse)\n"
                "  )\n"
                "}\n\n"
            )
        query_text += "from Expr result, Expr use\nwhere localUncheckedUse(result, use)"
        if include_nonlocal_use:
            query_text += " or nonLocalUncheckedUse(result, use)"
        query_text += f'\nselect use, "{message.replace(chr(34), chr(39))}"\n'
        return query_text

    def _compile_cpp_source_sink_flow(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        source_node = self._first_node(graph, QueryPlanNodeKind.SOURCE.value, "taint_source_call")
        sink_node = self._first_node(graph, QueryPlanNodeKind.SINK.value, "taint_sink_argument")
        sanitizer_node = self._first_node(graph, QueryPlanNodeKind.SANITIZER.value, "sanitizer_call")
        source_names = [
            str(name).strip()
            for name in source_node.properties.get("function_names", [])
            if str(name).strip()
        ] if source_node else []
        sink_names = [
            str(name).strip()
            for name in sink_node.properties.get("function_names", [])
            if str(name).strip()
        ] if sink_node else []
        sanitizer_names = [
            str(name).strip()
            for name in sanitizer_node.properties.get("function_names", [])
            if str(name).strip()
        ] if sanitizer_node else []
        if not source_names:
            source_names = ["getenv"]
        if not sink_names:
            sink_names = ["strcpy"]
        argument_index = int(sink_node.properties.get("argument_index", 0)) if sink_node is not None else 0
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "Potential unsafe data flow from source to sink."
        source_predicate_lines = [f'    call.getTarget().hasGlobalOrStdName("{name}")' for name in source_names[:8]]
        sink_predicate_lines = [f'      sinkCall.getTarget().hasGlobalOrStdName("{name}")' for name in sink_names[:8]]
        source_predicate = " or\n".join(source_predicate_lines) or '    call.getTarget().hasGlobalOrStdName("getenv")'
        sink_predicate = " or\n".join(sink_predicate_lines) or '      sinkCall.getTarget().hasGlobalOrStdName("strcpy")'
        imports = _dedupe(["cpp", "semmle.code.cpp.dataflow.DataFlow", *graph.imports])
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate isTaintSource(FunctionCall call) {\n"
            "  (\n"
            f"{source_predicate}\n"
            "  )\n"
            "}\n\n"
            "predicate isSinkArgument(Expr sinkArg) {\n"
            "  exists(FunctionCall sinkCall |\n"
            f"    sinkArg = sinkCall.getArgument({argument_index}) and\n"
            "    (\n"
            f"{sink_predicate}\n"
            "    )\n"
            "  )\n"
            "}\n\n"
        )
        if sanitizer_names:
            sanitizer_predicate_lines = [f'    call.getTarget().hasGlobalOrStdName("{name}")' for name in sanitizer_names[:8]]
            sanitizer_predicate = " or\n".join(sanitizer_predicate_lines)
            query_text += (
                "predicate isSanitizerCall(FunctionCall call) {\n"
                "  (\n"
                f"{sanitizer_predicate}\n"
                "  )\n"
                "}\n\n"
            )
        query_text += (
            "from FunctionCall sourceCall, Expr sinkArg\n"
            "where isTaintSource(sourceCall)\n"
            "  and isSinkArgument(sinkArg)\n"
            "  and DataFlow::localExprFlow(sourceCall, sinkArg)\n"
        )
        if sanitizer_names:
            query_text += (
                "  and not exists(FunctionCall sanitizer |\n"
                "    isSanitizerCall(sanitizer) and\n"
                "    DataFlow::localExprFlow(sourceCall, sanitizer) and\n"
                "    DataFlow::localExprFlow(sanitizer, sinkArg)\n"
                "  )\n"
            )
        query_text += f'select sinkArg, "{message.replace(chr(34), chr(39))}"\n'
        return query_text

    def _compile_cpp_assignment_in_condition(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "Assignment expression used in a conditional context."
        imports = _dedupe(["cpp", *graph.imports])
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate isConditionalTestContext(Expr e) {\n"
            "  exists(IfStmt stmt | stmt.getCondition().getAChild*() = e)\n"
            "  or exists(WhileStmt stmt | stmt.getCondition().getAChild*() = e)\n"
            "  or exists(DoStmt stmt | stmt.getCondition().getAChild*() = e)\n"
            "  or exists(ForStmt stmt | stmt.getCondition().getAChild*() = e)\n"
            "}\n\n"
            "from AssignExpr ae\n"
            "where\n"
            "  ae.fromSource() and\n"
            "  isConditionalTestContext(ae)\n"
            f'select ae, "{message.replace(chr(34), chr(39))}"\n'
        )
        return query_text

    def _compile_cpp_related_calls_same_expression(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        related_call = self._first_node(graph, QueryPlanNodeKind.SOURCE.value, "stateful_call")
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "Multiple related calls occur in the same expression."
        function_names = [
            str(name).strip()
            for name in related_call.properties.get("function_names", [])
            if str(name).strip()
        ] if related_call is not None else []
        hole_function_names = []
        for hole in graph.holes:
            if hole.hole_id == "related_call_refinement" and hole.content.strip():
                directives = hole.content.strip()
                if "function_names=" in directives:
                    for part in directives.split(";"):
                        key, _, value = part.partition("=")
                        if key.strip() == "function_names":
                            hole_function_names = _dedupe(item.strip() for item in value.split(","))
        function_names = _dedupe([*function_names, *hole_function_names])
        name_guard = ""
        if function_names:
            predicates = [f'      call.getTarget().hasName("{name}")' for name in function_names[:8]]
            name_guard = "  and (\n" + " or\n".join(predicates) + "\n  )\n"
        imports = _dedupe(["cpp", *graph.imports])
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate sharedMutableArgument(FunctionCall left, FunctionCall right) {\n"
            "  exists(AddressOfExpr laddr, AddressOfExpr raddr, VariableAccess lv, VariableAccess rv |\n"
            "    laddr = left.getAnArgument().getAChild*() and\n"
            "    raddr = right.getAnArgument().getAChild*() and\n"
            "    lv = laddr.getOperand().(VariableAccess) and\n"
            "    rv = raddr.getOperand().(VariableAccess) and\n"
            "    lv.getTarget() = rv.getTarget()\n"
            "  )\n"
            "}\n\n"
            "predicate relatedCalls(FunctionCall left, FunctionCall right) {\n"
            "  sharedMutableArgument(left, right)\n"
            "  or left.mayBeGloballyImpure()\n"
            "  or right.mayBeGloballyImpure()\n"
            "}\n\n"
            "predicate sameExpressionContext(FunctionCall left, FunctionCall right, Expr shared) {\n"
            "  left != right and\n"
            "  shared.getAChild*() = left and\n"
            "  shared.getAChild*() = right and\n"
            "  not exists(Expr smaller |\n"
            "    smaller != shared and\n"
            "    shared.getAChild+() = smaller and\n"
            "    smaller.getAChild*() = left and\n"
            "    smaller.getAChild*() = right\n"
            "  )\n"
            "}\n\n"
            "from Expr shared, FunctionCall left, FunctionCall right\n"
            "where\n"
            "  left.fromSource() and\n"
            "  right.fromSource() and\n"
            "  sameExpressionContext(left, right, shared) and\n"
            "  relatedCalls(left, right) and\n"
            "  (\n"
            "    left.getLocation().getStartLine() < right.getLocation().getStartLine()\n"
            "    or\n"
            "    left.getLocation().getStartLine() = right.getLocation().getStartLine() and\n"
            "    left.getLocation().getStartColumn() < right.getLocation().getStartColumn()\n"
            "  )\n"
        )
        if name_guard:
            query_text += (
                "  and exists(FunctionCall call |\n"
                "    call = left or call = right\n"
                f"{name_guard}"
                "  )\n"
            )
        query_text += f'select shared, "{message.replace(chr(34), chr(39))}"\n'
        return query_text

    def _compile_cpp_conditional_chain_completeness(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "If/else-if chains should end with a terminal else branch."
        imports = _dedupe(["cpp", *graph.imports])
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate elseIfDescendant(IfStmt root, IfStmt branch) {\n"
            "  branch = root.getElse().(IfStmt)\n"
            "  or exists(IfStmt mid |\n"
            "    mid = root.getElse().(IfStmt) and\n"
            "    elseIfDescendant(mid, branch)\n"
            "  )\n"
            "}\n\n"
            "predicate isTopLevelElseIfChain(IfStmt stmt) {\n"
            "  stmt.getElse() instanceof IfStmt and\n"
            "  not exists(IfStmt parent | parent.getElse() = stmt)\n"
            "}\n\n"
            "predicate missingTerminalElse(IfStmt stmt) {\n"
            "  isTopLevelElseIfChain(stmt) and\n"
            "  exists(IfStmt tail |\n"
            "    elseIfDescendant(stmt, tail) and\n"
            "    not exists(tail.getElse())\n"
            "  )\n"
            "}\n\n"
            "from IfStmt stmt\n"
            "where\n"
            "  stmt.fromSource() and\n"
            "  missingTerminalElse(stmt)\n"
            f'select stmt, "{message.replace(chr(34), chr(39))}"\n'
        )
        return query_text

    def _compile_cpp_loop_control_scope(self, graph: QueryPlanGraph, rule: RuleSpec) -> str:
        report_node = self._report_node(graph)
        raw_message = (
            str(report_node.properties.get("message", "")).strip()
            if report_node is not None
            else rule.description
        )
        message = _normalize_message(raw_message) or "For-loop control variables should not escape local scope."
        imports = _dedupe(["cpp", *graph.imports])
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            + "".join(f"import {import_name}\n" for import_name in imports)
            + "\n"
            "predicate isNonLocalControlVariable(ForStmt loop, VariableAccess access) {\n"
            "  loop.getInitialization().getAChild*() = access and\n"
            "  not access.getTarget() instanceof LocalVariable\n"
            "}\n\n"
            "from ForStmt loop, VariableAccess access\n"
            "where\n"
            "  loop.fromSource() and\n"
            "  isNonLocalControlVariable(loop, access)\n"
            f'select access, "{message.replace(chr(34), chr(39))}"\n'
        )
        return query_text

    def _first_node(self, graph: QueryPlanGraph, kind: str, operator: str) -> QueryPlanNode | None:
        for node in graph.nodes:
            if node.kind == kind and node.operator_name() == operator:
                return node
        return None

    def _report_node(self, graph: QueryPlanGraph) -> QueryPlanNode | None:
        for node in graph.nodes:
            if node.kind in {QueryPlanNodeKind.SELECT.value, QueryPlanNodeKind.REPORT.value}:
                return node
        return None

    def _has_operator(self, graph: QueryPlanGraph, kind: str, operator: str) -> bool:
        return any(node.kind == kind and node.operator_name() == operator for node in graph.nodes)

    def _has_nonlocal_use(self, graph: QueryPlanGraph) -> bool:
        for node in graph.nodes:
            if node.kind != QueryPlanNodeKind.USE.value:
                continue
            if node.operator_name() != "pointer_dereference":
                continue
            if str(node.properties.get("scope", "")).strip() == "nonlocal":
                return True
        return False

    def _hole_content(self, graph: QueryPlanGraph, hole_id: str) -> str:
        for hole in graph.holes:
            if hole.hole_id == hole_id and hole.content.strip():
                return hole.content.strip()
        return ""
