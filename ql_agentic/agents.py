from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from .codeql_executor import CodeQLExecutor
from .llm import LLMClient, LLMResponseError
from .models import (
    CandidateQuery,
    KnowledgeBundle,
    NextAction,
    QueryPlanEdge,
    QueryPlanGraph,
    QueryPlanHole,
    QueryPlanNode,
    RuleSpec,
    RunConfig,
    Subgoal,
    SubgoalPlan,
    TestCase,
    TestSuiteSpec,
    ValidationFeedback,
    ValidationReport,
)
from .progress import ProgressReporter
from .query_plan import QueryPlanCompiler, QueryPlanFactory, build_default_operator_library
from .retrieval import UnifiedRetriever
from .sandbox import PythonToolSandbox


LOWER_STOPWORDS = {
    "the",
    "and",
    "that",
    "with",
    "must",
    "before",
    "after",
    "rule",
    "this",
    "null",
    "pointer",
    "check",
    "checked",
    "using",
    "used",
    "include",
    "warning",
    "correct",
    "scenario",
    "scenarios",
}
CPP_KEYWORDS = {
    "if",
    "for",
    "while",
    "switch",
    "return",
    "sizeof",
    "void",
    "int",
    "char",
    "float",
    "double",
    "static",
}
DEFAULT_SOURCE_PREFERENCES = ["symbols", "meta_operations", "examples", "docs"]


def _summarize_test_suite(test_suite: TestSuiteSpec) -> str:
    return (
        f"{len(test_suite.positive_cases)} positive cases, "
        f"{len(test_suite.negative_cases)} negative cases, "
        f"{len(test_suite.test_cases)} total."
    )


def _extract_terms(text: str) -> list[str]:
    return re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", text)


def _extract_api_candidates(text: str) -> list[str]:
    candidates = []
    for term in _extract_terms(text):
        lowered = term.lower()
        if lowered in LOWER_STOPWORDS:
            continue
        if lowered.isalpha() and lowered == term.lower() and len(lowered) >= 3:
            candidates.append(lowered)
    return list(dict.fromkeys(candidates))


def _extract_case_calls(path: str | Path) -> list[str]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    definitions = set(
        re.findall(
            r"^\s*(?:[A-Za-z_][A-Za-z0-9_:\s*&<>]*\s+)+([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{",
            text,
            flags=re.MULTILINE,
        )
    )
    calls = re.findall(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", text)
    result = []
    for call in calls:
        lowered = call.lower()
        if lowered in CPP_KEYWORDS:
            continue
        if call in definitions:
            continue
        if lowered.startswith("check"):
            continue
        result.append(lowered)
    return list(dict.fromkeys(result))


def _normalize_message(text: str) -> str:
    return " ".join(text.replace('"', "'").split())


def _safe_rule_id(rule_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_/-]+", "-", rule_id).strip("-")


def _trim(text: str, max_chars: int = 1200) -> str:
    compact = text.strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    stripped = re.sub(r"^```(?:ql|codeql)?\s*", "", stripped)
    stripped = re.sub(r"\s*```$", "", stripped)
    return stripped.strip()


def _format_case_block(cases: list[TestCase], title: str, limit: int = 2, source_chars: int = 900) -> str:
    if not cases:
        return f"{title}: none"
    lines = [f"{title}:"]
    for case in cases[:limit]:
        code = ""
        case_path = Path(case.source_path)
        if case_path.exists():
            code = _trim(case_path.read_text(encoding="utf-8", errors="ignore"), max_chars=source_chars)
        lines.append(f"- {case.case_id}: {case.case_summary or 'no summary'}")
        if code:
            lines.append("```cpp")
            lines.append(code)
            lines.append("```")
    return "\n".join(lines)


def _format_feedback(feedback: ValidationFeedback | None) -> str:
    if feedback is None:
        return "No prior validation feedback."
    sections = [
        f"compile_status: {feedback.compile_status}",
        f"diagnosis_labels: {', '.join(feedback.diagnosis_labels) if feedback.diagnosis_labels else 'none'}",
        f"false_positives: {', '.join(feedback.false_positives) if feedback.false_positives else 'none'}",
        f"false_negatives: {', '.join(feedback.false_negatives) if feedback.false_negatives else 'none'}",
    ]
    if feedback.compile_errors:
        sections.append("compile_errors:")
        sections.extend(f"- {_trim(error, 300)}" for error in feedback.compile_errors[:3])
    if feedback.failed_case_summaries:
        sections.append("failed_case_summaries:")
        sections.extend(f"- {_trim(summary, 240)}" for summary in feedback.failed_case_summaries[:6])
    return "\n".join(sections)


def _format_bundle(bundle: KnowledgeBundle) -> str:
    lines: list[str] = []
    lines.append("Symbols:")
    if bundle.symbols:
        for symbol in bundle.symbols[:8]:
            lines.append(
                f"- {symbol.name} [{symbol.kind}] signature={_trim(symbol.signature, 120)} "
                f"comments={_trim(symbol.comments, 160)}"
            )
    else:
        lines.append("- none")
    lines.append("Meta operations:")
    if bundle.meta_operations:
        for record in bundle.meta_operations[:6]:
            lines.append(
                f"- op={_trim(record.meta_op, 100)} | impl={_trim(record.meta_impl, 200)} | "
                f"symbols={', '.join(record.used_symbols[:6]) or 'none'}"
            )
    else:
        lines.append("- none")
    lines.append("Example queries:")
    if bundle.examples:
        for example in bundle.examples[:3]:
            lines.append(f"- path={example.reference_path} tags={', '.join(example.tags[:5]) or 'none'}")
            lines.append("```ql")
            lines.append(_trim(example.query_text, 900))
            lines.append("```")
    else:
        lines.append("- none")
    lines.append("Docs:")
    if bundle.docs:
        for doc in bundle.docs[:4]:
            lines.append(f"- {doc.title} / {doc.section}: {_trim(doc.chunk_text, 260)}")
    else:
        lines.append("- none")
    return "\n".join(lines)


def _safe_list(value: Any, limit: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    result: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned:
            result.append(cleaned)
    return result[:limit]


def _safe_source_preferences(value: Any) -> list[str]:
    allowed = {"symbols", "meta_operations", "examples", "docs"}
    prefs = [item for item in _safe_list(value, limit=6) if item in allowed]
    return prefs or DEFAULT_SOURCE_PREFERENCES


def _extract_query_imports(query_text: str) -> list[str]:
    return re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)\s*$", query_text, flags=re.MULTILINE)


def _merge_bundle_records(existing: list[Any], incoming: list[Any], key_fn) -> list[Any]:
    seen = {key_fn(record) for record in existing}
    merged = list(existing)
    for record in incoming:
        key = key_fn(record)
        if key in seen:
            continue
        seen.add(key)
        merged.append(record)
    return merged


def _merge_bundle(base: KnowledgeBundle, extra: KnowledgeBundle) -> KnowledgeBundle:
    return KnowledgeBundle(
        symbols=_merge_bundle_records(base.symbols, extra.symbols, lambda record: record.symbol_id),
        meta_operations=_merge_bundle_records(base.meta_operations, extra.meta_operations, lambda record: record.op_id),
        examples=_merge_bundle_records(base.examples, extra.examples, lambda record: record.example_id),
        docs=_merge_bundle_records(base.docs, extra.docs, lambda record: record.doc_id),
    )


def _bundle_has_records(bundle: KnowledgeBundle) -> bool:
    return bool(bundle.symbols or bundle.meta_operations or bundle.examples or bundle.docs)


def _collect_rule_api_names(rule: RuleSpec, test_suite: TestSuiteSpec, positive_limit: int = 5) -> list[str]:
    positive_calls: list[str] = []
    for case in test_suite.positive_cases[:positive_limit]:
        positive_calls.extend(_extract_case_calls(case.source_path))
    positive_call_set = set(positive_calls)
    api_names = list(dict.fromkeys(positive_calls))
    for name in _extract_api_candidates(rule.description):
        if name in positive_call_set or "_" in name:
            api_names.append(name)
    return list(dict.fromkeys(api_names))


class PlanAgent:
    def __init__(
        self,
        llm_client: LLMClient | None = None,
        allow_heuristic_fallback: bool = True,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.reporter = reporter
        self.operator_library = build_default_operator_library()
        self.query_plan_factory = QueryPlanFactory(self.operator_library)

    def plan(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        round_id: int,
        previous_query: CandidateQuery | None = None,
        feedback: ValidationFeedback | None = None,
    ) -> SubgoalPlan:
        self._log("PLANNING", "plan_agent", "Creating subgoal plan.", round_id=round_id)
        if self.llm_client is not None:
            try:
                self._log("PLANNING", "plan_agent", "Requesting LLM plan.", round_id=round_id, model=self.llm_client.model)
                return self._llm_plan(rule, test_suite, round_id, previous_query=previous_query, feedback=feedback)
            except Exception as exc:
                self._log("PLAN_FALLBACK", "plan_agent", "LLM planning failed; using heuristic plan.", round_id=round_id, error=_trim(str(exc), 240))
                if not self.allow_heuristic_fallback:
                    raise
        self._log("PLANNING", "plan_agent", "Using heuristic plan.", round_id=round_id)
        return self._heuristic_plan(rule, test_suite, round_id, previous_query=previous_query, feedback=feedback)

    def _llm_plan(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        round_id: int,
        previous_query: CandidateQuery | None = None,
        feedback: ValidationFeedback | None = None,
    ) -> SubgoalPlan:
        api_names = _collect_rule_api_names(rule, test_suite)
        family_catalog = self.query_plan_factory.format_families_for_prompt()
        system_prompt = (
            "You are PlanAgent for a closed-loop CodeQL query synthesis system. "
            "Decompose the task into concrete retrieval-guided subgoals. "
            "Respond with one JSON object only."
        )
        user_prompt = (
            "Create a short execution plan for the next CodeQL synthesis round.\n\n"
            "Output schema:\n"
            "{\n"
            '  "preferred_graph_families": ["family1", "family2"],\n'
            '  "family_rationale": "short string",\n'
            '  "repair_focus": "short string",\n'
            '  "notes": "short string",\n'
            '  "subgoals": [\n'
            "    {\n"
            '      "goal": "what to do",\n'
            '      "success_criteria": "how to know it succeeded",\n'
            '      "retrieval_hints": ["hint1", "hint2"],\n'
            '      "source_preferences": ["symbols", "meta_operations", "examples", "docs"]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Round: {round_id}\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            f"Candidate API names: {', '.join(api_names) or 'none'}\n"
            f"Supported graph families:\n{family_catalog}\n\n"
            f"Test suite summary: {_summarize_test_suite(test_suite)}\n\n"
            f"{_format_case_block(test_suite.positive_cases, 'Positive cases', limit=2)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=2)}\n\n"
            f"Previous query:\n```ql\n{_trim(previous_query.query_text, 1200) if previous_query else 'none'}\n```\n\n"
            f"Validation feedback:\n{_format_feedback(feedback)}"
        )
        payload, _ = self.llm_client.complete_json(system_prompt, user_prompt, temperature=0.1)
        subgoals: list[Subgoal] = []
        for raw_subgoal in payload.get("subgoals", [])[:6]:
            if not isinstance(raw_subgoal, dict):
                continue
            goal = str(raw_subgoal.get("goal", "")).strip()
            success_criteria = str(raw_subgoal.get("success_criteria", "")).strip()
            if not goal or not success_criteria:
                continue
            subgoals.append(
                Subgoal(
                    goal=goal,
                    success_criteria=success_criteria,
                    retrieval_hints=_safe_list(raw_subgoal.get("retrieval_hints"), limit=8),
                    source_preferences=_safe_source_preferences(raw_subgoal.get("source_preferences")),
                )
            )
        if not subgoals:
            raise LLMResponseError("PlanAgent LLM response did not contain usable subgoals.")
        notes = str(payload.get("notes", "")).strip() or f"Rule: {rule.title}. Tests: {_summarize_test_suite(test_suite)}"
        repair_focus = str(payload.get("repair_focus", "")).strip() or "llm-guided synthesis"
        known_families = {family.intent for family in self.query_plan_factory.families}
        preferred_graph_families = [
            family
            for family in _safe_list(payload.get("preferred_graph_families"), limit=4)
            if family in known_families
        ]
        if not preferred_graph_families:
            preferred_graph_families = self.query_plan_factory.suggest_families(rule, api_names)[:3]
        family_rationale = str(payload.get("family_rationale", "")).strip()
        if not family_rationale and preferred_graph_families:
            family_rationale = f"Preferred graph families: {', '.join(preferred_graph_families)}."
        self._log("PLAN_READY", "plan_agent", "LLM plan created.", round_id=round_id, subgoals=len(subgoals))
        return SubgoalPlan(
            round_id=round_id,
            subgoals=subgoals,
            preferred_graph_families=preferred_graph_families,
            family_rationale=family_rationale,
            repair_focus=repair_focus,
            notes=notes,
        )

    def _heuristic_plan(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        round_id: int,
        previous_query: CandidateQuery | None = None,
        feedback: ValidationFeedback | None = None,
    ) -> SubgoalPlan:
        feedback = feedback or ValidationFeedback()
        rule_terms = _extract_api_candidates(rule.description)[:6]
        api_names = _collect_rule_api_names(rule, test_suite)
        preferred_graph_families = self.query_plan_factory.suggest_families(rule, api_names)[:3]
        repair_focus = ", ".join(feedback.diagnosis_labels) if feedback.diagnosis_labels else "initial synthesis"
        subgoals = [
            Subgoal(
                goal="Identify the target program entities and misuse pattern from the rule and tests.",
                success_criteria="Entity type, suspicious API, and violation trigger are explicit.",
                retrieval_hints=rule_terms + ["entity", "violation", "pattern"],
                source_preferences=["meta_operations", "docs", "examples"],
            ),
            Subgoal(
                goal="Select candidate CodeQL classes, predicates, and imports that can express the pattern.",
                success_criteria="A stable, compilable query skeleton is grounded in retrieved symbols and examples.",
                retrieval_hints=rule_terms + ["predicate", "class", rule.language],
                source_preferences=["symbols", "examples", "meta_operations"],
            ),
            Subgoal(
                goal="Generate a query that compiles in the real CodeQL pack and can be evaluated on all tests.",
                success_criteria="Query has metadata, imports, helper predicates, and executable clauses.",
                retrieval_hints=["metadata", "import", "compile", "query"],
                source_preferences=["examples", "docs"],
            ),
        ]
        if feedback.false_positives or feedback.false_negatives:
            subgoals.append(
                Subgoal(
                    goal="Revise the query using case-level false-positive and false-negative feedback.",
                    success_criteria="The next candidate query addresses concrete failure cases and diagnostics.",
                    retrieval_hints=feedback.diagnosis_labels + feedback.failed_case_summaries[:6],
                    source_preferences=["examples", "meta_operations", "symbols", "docs"],
                )
            )
        notes = f"Rule: {rule.title}. Tests: {_summarize_test_suite(test_suite)}"
        if previous_query:
            notes += " Previous query exists."
        family_rationale = (
            f"Heuristic family ranking from rule/test signals: {', '.join(preferred_graph_families)}."
            if preferred_graph_families
            else ""
        )
        return SubgoalPlan(
            round_id=round_id,
            subgoals=subgoals,
            preferred_graph_families=preferred_graph_families,
            family_rationale=family_rationale,
            repair_focus=repair_focus,
            notes=notes,
        )

    def _log(self, status: str, step: str, message: str, **fields: object) -> None:
        if self.reporter is not None:
            self.reporter.log(status, step, message, **fields)


class GenAgent:
    def __init__(
        self,
        retriever: UnifiedRetriever,
        llm_client: LLMClient | None = None,
        sandbox: PythonToolSandbox | None = None,
        executor: CodeQLExecutor | None = None,
        enable_compile_in_loop: bool = False,
        max_tool_rounds: int = 1,
        enable_agentic_retrieval: bool = True,
        allow_heuristic_fallback: bool = True,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm_client = llm_client
        self.sandbox = sandbox
        self.executor = executor
        self.enable_compile_in_loop = enable_compile_in_loop
        self.max_tool_rounds = max_tool_rounds
        self.enable_agentic_retrieval = enable_agentic_retrieval
        self.allow_heuristic_fallback = allow_heuristic_fallback
        self.reporter = reporter
        self.operator_library = build_default_operator_library()
        self.query_plan_factory = QueryPlanFactory(self.operator_library)
        self.query_plan_compiler = QueryPlanCompiler(self.operator_library)

    def generate(
        self,
        plan: SubgoalPlan,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback | None = None,
        previous_query: CandidateQuery | None = None,
        top_k: int = 5,
        round_id: int = 0,
    ) -> tuple[CandidateQuery, KnowledgeBundle, list[str]]:
        self._log("GENERATING", "gen_agent", "Preparing retrieval and query generation.", top_k=top_k)
        feedback = feedback or ValidationFeedback()
        api_names = self._collect_api_names(rule, test_suite)
        aggregate_bundle = KnowledgeBundle()
        traces: list[str] = []
        graph_attempted = False
        current_query_text = previous_query.query_text if previous_query else ""
        current_imports = list(previous_query.imports) if previous_query else []
        current_symbols = list(previous_query.referenced_symbols) if previous_query else []
        llm_failed = False
        for subgoal_index, subgoal in enumerate(plan.subgoals, start=1):
            subgoal_bundle = KnowledgeBundle()
            if self.llm_client is not None and self.enable_agentic_retrieval:
                subgoal_bundle, retrieval_traces = self._llm_retrieve_for_subgoal(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    total_subgoals=len(plan.subgoals),
                    round_id=round_id,
                    rule=rule,
                    test_suite=test_suite,
                    feedback=feedback,
                    aggregate_bundle=aggregate_bundle,
                    api_names=api_names,
                    top_k=top_k,
                    context_id=f"subgoal_{subgoal_index}",
                )
                traces.extend(retrieval_traces)
            if not _bundle_has_records(subgoal_bundle):
                fallback_bundle = self._retrieve_for_subgoal(
                    subgoal=subgoal,
                    rule=rule,
                    feedback=feedback,
                    api_names=api_names,
                    top_k=top_k,
                )
                if _bundle_has_records(fallback_bundle):
                    traces.append(
                        f"subgoal_{subgoal_index}_deterministic_retrieval_fallback: "
                        f"symbols={len(fallback_bundle.symbols)} examples={len(fallback_bundle.examples)} "
                        f"meta_ops={len(fallback_bundle.meta_operations)} docs={len(fallback_bundle.docs)}"
                    )
                subgoal_bundle = _merge_bundle(subgoal_bundle, fallback_bundle)
            aggregate_bundle = _merge_bundle(aggregate_bundle, subgoal_bundle)
            traces.append(
                f"subgoal_{subgoal_index}: prefs={','.join(subgoal.source_preferences)} "
                f"symbols={len(subgoal_bundle.symbols)} examples={len(subgoal_bundle.examples)} "
                f"meta_ops={len(subgoal_bundle.meta_operations)} docs={len(subgoal_bundle.docs)}"
            )
            self._log(
                "RETRIEVAL_READY",
                "gen_agent",
                "Subgoal knowledge retrieval finished.",
                round_id=round_id,
                subgoal_index=subgoal_index,
                symbols=len(subgoal_bundle.symbols),
                meta_operations=len(subgoal_bundle.meta_operations),
                examples=len(subgoal_bundle.examples),
                docs=len(subgoal_bundle.docs),
            )
            if not graph_attempted:
                graph_attempted = True
                graph_candidate, aggregate_bundle, graph_traces = self._maybe_build_graph_candidate(
                    rule=rule,
                    test_suite=test_suite,
                    feedback=feedback,
                    previous_query=previous_query,
                    aggregate_bundle=aggregate_bundle,
                    api_names=api_names,
                    preferred_graph_families=plan.preferred_graph_families,
                    top_k=top_k,
                    round_id=round_id,
                )
                traces.extend(graph_traces)
                if graph_candidate is not None:
                    self._log(
                        "QUERY_READY",
                        "gen_agent",
                        "Query-plan backend generated candidate query.",
                        round_id=round_id,
                        imports=len(graph_candidate.imports),
                    )
                    return graph_candidate, aggregate_bundle, traces
            if self.llm_client is None:
                continue
            try:
                self._log(
                    "GENERATING",
                    "gen_agent",
                    "Executing subgoal with LLM and tools.",
                    round_id=round_id,
                    subgoal_index=subgoal_index,
                    model=self.llm_client.model,
                )
                (
                    current_query_text,
                    current_imports,
                    current_symbols,
                    subgoal_traces,
                    aggregate_bundle,
                ) = self._llm_execute_subgoal(
                    subgoal=subgoal,
                    subgoal_index=subgoal_index,
                    total_subgoals=len(plan.subgoals),
                    round_id=round_id,
                    rule=rule,
                    test_suite=test_suite,
                    feedback=feedback,
                    previous_query=previous_query,
                    current_query_text=current_query_text,
                    current_imports=current_imports,
                    current_symbols=current_symbols,
                    local_bundle=subgoal_bundle,
                    aggregate_bundle=aggregate_bundle,
                    api_names=api_names,
                )
                traces.extend(subgoal_traces)
            except Exception as exc:
                llm_failed = True
                traces.append(f"llm_generation_failed_subgoal_{subgoal_index}: {_trim(str(exc), 500)}")
                self._log(
                    "GEN_FALLBACK",
                    "gen_agent",
                    "LLM subgoal execution failed; falling back to heuristic query generation.",
                    round_id=round_id,
                    subgoal_index=subgoal_index,
                    error=_trim(str(exc), 240),
                )
                if not self.allow_heuristic_fallback:
                    raise
                break
        if self.llm_client is not None and current_query_text:
            candidate = CandidateQuery(
                query_text=current_query_text,
                imports=current_imports or _extract_query_imports(current_query_text),
                referenced_symbols=current_symbols or [record.name for record in aggregate_bundle.symbols[:8]],
                generation_rationale="LLM-generated query using sequential subgoal execution and compile-in-the-loop.",
            )
            self._log("QUERY_READY", "gen_agent", "LLM generated candidate query.", imports=len(candidate.imports))
            return candidate, aggregate_bundle, traces
        if self.sandbox and feedback.failed_case_summaries:
            sandbox_code = (
                "cases = []\n"
                f"cases.extend({feedback.false_negatives!r})\n"
                f"cases.extend({feedback.false_positives!r})\n"
                "print('failed_cases', len(cases))\n"
            )
            traces.append(f"python_tool: {self.sandbox.run(sandbox_code).stderr or 'ok'}")
        query = self._build_candidate(rule, test_suite, aggregate_bundle, feedback, previous_query, api_names)
        self._log("QUERY_READY", "gen_agent", "Heuristic candidate query generated.", imports=len(query.imports))
        return query, aggregate_bundle, traces

    def _maybe_build_graph_candidate(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        aggregate_bundle: KnowledgeBundle,
        api_names: list[str],
        preferred_graph_families: list[str],
        top_k: int,
        round_id: int,
    ) -> tuple[CandidateQuery | None, KnowledgeBundle, list[str]]:
        if self.enable_agentic_retrieval and self.llm_client is not None:
            graph_retrieval_subgoal = Subgoal(
                goal="Collect grounded operator knowledge for graph planning, especially source, use, guard, and flow semantics.",
                success_criteria="At least two complementary knowledge sources ground the graph with reusable operators or examples.",
                retrieval_hints=[
                    *api_names[:6],
                    *feedback.diagnosis_labels[:4],
                    "source operator",
                    "use operator",
                    "guard predicate",
                    "data flow",
                    "dominates",
                ],
                source_preferences=["symbols", "examples", "docs", "meta_operations"],
            )
            graph_bundle, graph_retrieval_traces = self._llm_retrieve_for_subgoal(
                subgoal=graph_retrieval_subgoal,
                subgoal_index=0,
                total_subgoals=0,
                round_id=round_id,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                aggregate_bundle=aggregate_bundle,
                api_names=api_names,
                top_k=max(3, top_k),
                context_id="graph_plan",
            )
            aggregate_bundle = _merge_bundle(aggregate_bundle, graph_bundle)
            traces: list[str] = list(graph_retrieval_traces)
        else:
            traces = []
        graph = self.query_plan_factory.infer_graph(
            rule,
            api_names,
            feedback,
            aggregate_bundle,
            preferred_families=preferred_graph_families,
        )
        if graph is None and self.llm_client is not None:
            graph, llm_traces = self._llm_plan_query_graph(
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                bundle=aggregate_bundle,
                api_names=api_names,
                preferred_graph_families=preferred_graph_families,
            )
            traces.extend(llm_traces)
        if graph is None:
            return None, aggregate_bundle, traces
        base_graph = deepcopy(graph)
        if (
            graph.holes
            and self.llm_client is not None
            and self.enable_agentic_retrieval
            and (feedback.false_positives or feedback.false_negatives or feedback.failed_case_summaries)
        ):
            hole_retrieval_subgoal = Subgoal(
                goal="Collect precise knowledge to fill local graph holes without inventing CodeQL APIs.",
                success_criteria="Open holes are grounded by examples, docs, or symbols that directly support a compilable local refinement.",
                retrieval_hints=[
                    *[hole.description for hole in graph.holes[:4]],
                    *feedback.failed_case_summaries[:4],
                    "compile-safe local predicate refinement",
                    "boolean alias guard",
                ],
                source_preferences=["examples", "docs", "symbols", "meta_operations"],
            )
            hole_bundle, hole_retrieval_traces = self._llm_retrieve_for_subgoal(
                subgoal=hole_retrieval_subgoal,
                subgoal_index=0,
                total_subgoals=0,
                round_id=round_id,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                aggregate_bundle=aggregate_bundle,
                api_names=api_names,
                top_k=max(3, top_k),
                context_id="hole_fill",
            )
            aggregate_bundle = _merge_bundle(aggregate_bundle, hole_bundle)
            traces.extend(hole_retrieval_traces)
        if graph.holes and self.llm_client is not None:
            graph, hole_traces = self._llm_fill_query_plan_holes(
                graph=graph,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                bundle=aggregate_bundle,
            )
            traces.extend(hole_traces)
        graph = self.query_plan_factory.apply_hole_fills(graph)
        traces = [
            *traces,
            f"query_plan_graph_preferences: {', '.join(preferred_graph_families) or 'none'}",
            f"query_plan_graph_intent: {graph.intent}",
            f"query_plan_graph_nodes: {self._format_query_plan_nodes(graph)}",
            f"query_plan_graph_edges: {self._format_query_plan_edges(graph)}",
            f"query_plan_graph_holes: {self._format_query_plan_holes(graph)}",
        ]
        graph_was_refined = graph is not base_graph
        compile_plan = self.query_plan_compiler.compile(graph, rule)
        graph = compile_plan.normalized_graph
        if compile_plan.validation.warnings:
            traces.append(
                "query_plan_graph_validation_warnings: "
                f"{self._format_query_plan_validation_issues(compile_plan.validation.warnings)}"
            )
        if compile_plan.validation.errors:
            traces.append(
                "query_plan_graph_validation_errors: "
                f"{self._format_query_plan_validation_issues(compile_plan.validation.errors)}"
            )
            return None, aggregate_bundle, traces
        query_text = compile_plan.query_text
        if not query_text:
            traces.append("query_plan_graph_compile_skipped: unsupported graph")
            return None, aggregate_bundle, traces
        if compile_plan.compiler_name:
            traces.append(f"query_plan_graph_compiler: {compile_plan.compiler_name}")
        if self.enable_compile_in_loop and self.executor is not None:
            compile_result = self._compile_candidate_in_loop(
                rule=rule,
                round_id=round_id,
                subgoal_index=0,
                tool_round=0,
                query_text=query_text,
            )
            if not compile_result.success:
                error_text = compile_result.stderr.strip() or compile_result.stdout.strip()
                if graph_was_refined:
                    fallback_plan = self.query_plan_compiler.compile(base_graph, rule)
                    if fallback_plan.validation.errors:
                        traces.append(
                            "query_plan_graph_fallback_validation_errors: "
                            f"{self._format_query_plan_validation_issues(fallback_plan.validation.errors)}"
                        )
                        return None, aggregate_bundle, traces
                    fallback_query_text = fallback_plan.query_text
                    if not fallback_query_text:
                        traces.append("query_plan_graph_fallback_compile_skipped: unsupported base graph")
                        return None, aggregate_bundle, traces
                    fallback_result = self._compile_candidate_in_loop(
                        rule=rule,
                        round_id=round_id,
                        subgoal_index=0,
                        tool_round=1,
                        query_text=fallback_query_text,
                    )
                    if fallback_result.success:
                        traces.append("query_plan_graph_hole_fill_reverted_after_compile_failure")
                        traces.append(f"query_plan_graph_compile_failed: {_trim(error_text, 600)}")
                        graph = fallback_plan.normalized_graph
                        query_text = fallback_query_text
                        compile_result = fallback_result
                    else:
                        fallback_error = fallback_result.stderr.strip() or fallback_result.stdout.strip()
                        traces.append(f"query_plan_graph_compile_failed: {_trim(error_text, 600)}")
                        traces.append(f"query_plan_graph_fallback_compile_failed: {_trim(fallback_error, 600)}")
                        self._log(
                            "COMPILE_FAILED",
                            "gen_agent",
                            "Query-plan candidate failed compile check.",
                            round_id=round_id,
                            stderr=_trim(_normalize_message(error_text), 1200),
                        )
                        return None, aggregate_bundle, traces
                else:
                    traces.append(f"query_plan_graph_compile_failed: {_trim(error_text, 600)}")
                    self._log(
                        "COMPILE_FAILED",
                        "gen_agent",
                        "Query-plan candidate failed compile check.",
                        round_id=round_id,
                        stderr=_trim(_normalize_message(error_text), 1200),
                    )
                    return None, aggregate_bundle, traces
            traces.append("query_plan_graph_compile_success")
        rationale = (
            f"Query-plan backend selected. intent={graph.intent}; "
            f"nodes={len(graph.nodes)}; edges={len(graph.edges)}; "
            f"holes={len(graph.holes)}."
        )
        if previous_query:
            rationale += " Revision mode was enabled."
        source_names = self._graph_source_names(graph)
        candidate = CandidateQuery(
            query_text=query_text,
            imports=graph.imports or ["cpp", "semmle.code.cpp.controlflow.DefinitionsAndUses", "semmle.code.cpp.controlflow.Dereferenced"],
            referenced_symbols=["AllocationExpr", "VariableAccess", *source_names[:6]],
            generation_rationale=rationale,
        )
        return candidate, aggregate_bundle, traces

    def _graph_source_names(self, graph: QueryPlanGraph) -> list[str]:
        for node in graph.nodes:
            if node.kind == "source" and node.operator_name() in {"allocation_call", "call_result", "taint_source_call"}:
                value = node.properties.get("function_names", [])
                return [str(item) for item in value if str(item).strip()]
        return []

    def _format_query_plan_nodes(self, graph: QueryPlanGraph) -> str:
        parts = []
        for node in graph.nodes:
            operator = node.operator_name()
            parts.append(f"{node.node_id}:{node.kind}:{operator or node.label or 'none'}")
        return "; ".join(parts) or "none"

    def _format_query_plan_edges(self, graph: QueryPlanGraph) -> str:
        parts = [f"{edge.source_id}->{edge.target_id}:{edge.relation}" for edge in graph.edges]
        return "; ".join(parts) or "none"

    def _format_query_plan_holes(self, graph: QueryPlanGraph) -> str:
        parts = []
        for hole in graph.holes:
            parts.append(f"{hole.hole_id}:{hole.hole_kind}:{hole.status}")
        return "; ".join(parts) or "none"

    def _bundle_source_coverage(self, bundle: KnowledgeBundle) -> list[str]:
        coverage: list[str] = []
        if bundle.symbols:
            coverage.append("symbols")
        if bundle.examples:
            coverage.append("examples")
        if bundle.meta_operations:
            coverage.append("meta_operations")
        if bundle.docs:
            coverage.append("docs")
        return coverage

    def _missing_preferred_sources(self, preferred_sources: list[str], bundle: KnowledgeBundle) -> list[str]:
        coverage = set(self._bundle_source_coverage(bundle))
        return [source for source in preferred_sources if source not in coverage]

    def _format_retrieval_history(self, history: list[dict[str, object]]) -> str:
        if not history:
            return "none"
        lines = []
        for item in history[-6:]:
            lines.append(
                f"- action={item.get('action')} query={item.get('query')} matches={item.get('matches')}"
            )
        return "\n".join(lines)

    def _is_redundant_retrieval_request(
        self,
        history: list[dict[str, object]],
        action: str,
        lookup_query: str,
    ) -> bool:
        normalized_query = " ".join(lookup_query.lower().split())
        for item in reversed(history):
            if item.get("action") != action:
                continue
            if item.get("query") != normalized_query:
                continue
            if int(item.get("matches", 0)) > 0:
                return True
        return False

    def _format_query_plan_validation_issues(self, issues: list[Any]) -> str:
        parts: list[str] = []
        for issue in issues[:6]:
            code = str(getattr(issue, "code", "")).strip()
            message = _trim(str(getattr(issue, "message", "")).strip(), 140)
            ref = str(getattr(issue, "ref", "")).strip()
            if ref:
                parts.append(f"{code}@{ref}:{message}")
            else:
                parts.append(f"{code}:{message}")
        return "; ".join(parts) or "none"

    def _llm_plan_query_graph(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        bundle: KnowledgeBundle,
        api_names: list[str],
        preferred_graph_families: list[str],
    ) -> tuple[QueryPlanGraph | None, list[str]]:
        if self.llm_client is None:
            return None, []
        system_prompt = (
            "You are GenAgent's query-plan graph planner for CodeQL. "
            "Do not generate a full query. Produce a compact graph of analysis operators, flows, guards, and report targets. "
            "Return one JSON object only."
        )
        operator_catalog = self.operator_library.format_for_prompt(rule.language, limit_per_kind=5)
        family_catalog = self.query_plan_factory.format_families_for_prompt()
        user_prompt = (
            "Output schema:\n"
            "{\n"
            '  "action": "emit_graph" | "skip",\n'
            '  "reasoning_summary": "short string",\n'
            '  "graph": {\n'
            '    "graph_id": "string",\n'
            '    "intent": "string",\n'
            '    "imports": ["cpp"],\n'
            '    "notes": "string",\n'
            '    "nodes": [{"node_id":"source","kind":"source","label":"...","operator":"call_result","properties":{"function_names":["malloc"]}}],\n'
            '    "edges": [{"source_id":"source","target_id":"sink","relation":"flows_to","required":true,"properties":{}}],\n'
            '    "holes": [{"hole_id":"guard_hole","target_node_id":"guard","description":"...","hole_kind":"predicate_disjunct","status":"open","content":""}]\n'
            "  }\n"
            "}\n\n"
            "Constraints:\n"
            "- Prefer a small graph of reusable analysis operators.\n"
            "- Do not emit CodeQL query text.\n"
            "- Use graph nodes for source, binding, use, guard, sanitizer, state, or report.\n"
            "- Every node must include an explicit operator field.\n"
            "- Prefer one of the supported analysis families when it fits the rule.\n"
            "- Use edges such as flows_to, binds_to, guards, dominates, sanitizes, reports_on.\n"
            "- Ground graph nodes in retrieved knowledge whenever possible.\n"
            "- Do not invent CodeQL APIs, classes, or imports that are not supported by the retrieved bundle.\n"
            "- If the retrieved knowledge is too weak, return skip instead of hallucinating.\n\n"
            f"Supported graph families:\n{family_catalog}\n\n"
            f"Available operators for {rule.language}:\n{operator_catalog}\n\n"
            f"Preferred graph families from PlanAgent: {', '.join(preferred_graph_families) or 'none'}\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            f"Candidate API names: {', '.join(api_names) or 'none'}\n"
            f"Validation feedback:\n{_format_feedback(feedback)}\n\n"
            f"{_format_case_block(test_suite.positive_cases, 'Positive cases', limit=1, source_chars=500)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=1, source_chars=500)}\n\n"
            f"Retrieved knowledge:\n{_format_bundle(bundle)}"
        )
        try:
            payload, completion = self.llm_client.complete_json(system_prompt, user_prompt, temperature=0.0)
        except Exception as exc:
            return None, [f"query_plan_graph_llm_failed: {_trim(str(exc), 500)}"]
        action = str(payload.get("action", "skip")).strip().lower()
        traces = [f"query_plan_graph_llm_action: {action}", f"query_plan_graph_llm_raw: {_trim(completion.text, 800)}"]
        if action != "emit_graph":
            return None, traces
        graph_payload = payload.get("graph")
        if not isinstance(graph_payload, dict):
            traces.append("query_plan_graph_llm_invalid_payload")
            return None, traces
        graph = self._graph_from_payload(graph_payload, rule.language)
        if graph is None:
            traces.append("query_plan_graph_llm_parse_failed")
            return None, traces
        validation = self.query_plan_compiler.operator_library.validate_graph(graph)
        if validation.errors:
            traces.append(
                "query_plan_graph_llm_validation_errors: "
                f"{self._format_query_plan_validation_issues(validation.errors)}"
            )
            return None, traces
        if validation.warnings:
            traces.append(
                "query_plan_graph_llm_validation_warnings: "
                f"{self._format_query_plan_validation_issues(validation.warnings)}"
            )
        graph = validation.normalized_graph
        traces.append("query_plan_graph_llm_success")
        return graph, traces

    def _llm_fill_query_plan_holes(
        self,
        graph: QueryPlanGraph,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        bundle: KnowledgeBundle,
    ) -> tuple[QueryPlanGraph, list[str]]:
        if self.llm_client is None or not graph.holes:
            return graph, []
        if not (feedback.false_positives or feedback.false_negatives or feedback.failed_case_summaries):
            return graph, []
        system_prompt = (
            "You are GenAgent's local hole-filling module for a CodeQL query-plan graph. "
            "Do not rewrite the whole graph. Only fill narrow predicate holes. "
            "Return one JSON object only."
        )
        hole_lines = [
            f"- {hole.hole_id} target={hole.target_node_id} kind={hole.hole_kind} description={hole.description}"
            for hole in graph.holes
            if hole.status == "open"
        ]
        user_prompt = (
            "Output schema:\n"
            "{\n"
            '  "action": "fill_holes" | "skip",\n'
            '  "reasoning_summary": "short string",\n'
            '  "hole_fills": [{"hole_id":"string","content":"hole-specific content"}]\n'
            "}\n\n"
            "Constraints:\n"
            "- Only fill listed holes.\n"
            "- For predicate_disjunct holes, return a short local QL boolean snippet only, not a full predicate or query.\n"
            "- For relation_refinement holes, return semicolon-separated directives such as 'function_names=strcpy,sprintf; argument_index=1'.\n"
            "- For source_refinement holes, return directives such as 'function_names=getenv,recv'.\n"
            "- Predicate snippets must compile when spliced into the target predicate.\n"
            "- Directive-style refinements must only use function names or integers grounded by retrieved knowledge.\n"
            "- Prefer retrieved examples, docs, or exact symbols over guesses.\n"
            "- Do not invent types, methods, or helper predicates.\n"
            "- If uncertain, return skip.\n\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Open holes:\n" + "\n".join(hole_lines) + "\n\n"
            f"Validation feedback:\n{_format_feedback(feedback)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=2, source_chars=700)}\n\n"
            f"Retrieved knowledge:\n{_format_bundle(bundle)}"
        )
        try:
            payload, completion = self.llm_client.complete_json(system_prompt, user_prompt, temperature=0.0)
        except Exception as exc:
            return graph, [f"query_plan_hole_fill_failed: {_trim(str(exc), 500)}"]
        action = str(payload.get("action", "skip")).strip().lower()
        traces = [f"query_plan_hole_fill_action: {action}", f"query_plan_hole_fill_raw: {_trim(completion.text, 800)}"]
        if action != "fill_holes":
            return graph, traces
        fills = payload.get("hole_fills")
        if not isinstance(fills, list):
            return graph, traces
        hole_map = {hole.hole_id: hole for hole in graph.holes}
        updated = False
        for item in fills:
            if not isinstance(item, dict):
                continue
            hole_id = str(item.get("hole_id", "")).strip()
            content = str(item.get("content", "")).strip()
            if not hole_id or not content or hole_id not in hole_map:
                continue
            target = hole_map[hole_id]
            target.content = content
            target.status = "filled"
            updated = True
        if updated:
            traces.append("query_plan_hole_fill_success")
        return graph, traces

    def _graph_from_payload(self, payload: dict[str, Any], language: str) -> QueryPlanGraph | None:
        graph_id = str(payload.get("graph_id", "")).strip() or "llm-graph"
        intent = str(payload.get("intent", "")).strip() or "generic_query_plan"
        imports = _safe_list(payload.get("imports"), limit=12)
        notes = str(payload.get("notes", "")).strip()
        nodes_payload = payload.get("nodes")
        edges_payload = payload.get("edges")
        holes_payload = payload.get("holes")
        if not isinstance(nodes_payload, list) or not isinstance(edges_payload, list):
            return None
        nodes: list[QueryPlanNode] = []
        for item in nodes_payload:
            if not isinstance(item, dict):
                continue
            node_id = str(item.get("node_id", "")).strip()
            kind = str(item.get("kind", "")).strip()
            if not node_id or not kind:
                continue
            label = str(item.get("label", "")).strip()
            properties = item.get("properties") if isinstance(item.get("properties"), dict) else {}
            operator = str(item.get("operator", "")).strip() or str(properties.get("operator", "")).strip()
            nodes.append(
                QueryPlanNode(
                    node_id=node_id,
                    kind=kind,
                    label=label,
                    operator=operator,
                    properties=properties,
                )
            )
        edges: list[QueryPlanEdge] = []
        for item in edges_payload:
            if not isinstance(item, dict):
                continue
            source_id = str(item.get("source_id", "")).strip()
            target_id = str(item.get("target_id", "")).strip()
            relation = str(item.get("relation", "")).strip()
            if not source_id or not target_id or not relation:
                continue
            required = bool(item.get("required", True))
            properties = item.get("properties") if isinstance(item.get("properties"), dict) else {}
            edges.append(QueryPlanEdge(source_id=source_id, target_id=target_id, relation=relation, required=required, properties=properties))
        holes: list[QueryPlanHole] = []
        if isinstance(holes_payload, list):
            for item in holes_payload:
                if not isinstance(item, dict):
                    continue
                hole_id = str(item.get("hole_id", "")).strip()
                target_node_id = str(item.get("target_node_id", "")).strip()
                description = str(item.get("description", "")).strip()
                if not hole_id or not target_node_id:
                    continue
                holes.append(
                    QueryPlanHole(
                        hole_id=hole_id,
                        target_node_id=target_node_id,
                        description=description,
                        hole_kind=str(item.get("hole_kind", "predicate_refinement")).strip() or "predicate_refinement",
                        status=str(item.get("status", "open")).strip() or "open",
                        content=str(item.get("content", "")).strip(),
                    )
                )
        if not nodes:
            return None
        return QueryPlanGraph(
            graph_id=graph_id,
            language=language,
            intent=intent,
            nodes=nodes,
            edges=edges,
            holes=holes,
            imports=imports,
            notes=notes,
        )

    def _llm_retrieve_for_subgoal(
        self,
        subgoal: Subgoal,
        subgoal_index: int,
        total_subgoals: int,
        round_id: int,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        aggregate_bundle: KnowledgeBundle,
        api_names: list[str],
        top_k: int,
        context_id: str = "",
    ) -> tuple[KnowledgeBundle, list[str]]:
        if self.llm_client is None:
            return KnowledgeBundle(), []
        local_bundle = KnowledgeBundle()
        traces: list[str] = []
        tool_result = "none"
        last_compile_error = "\n".join(feedback.compile_errors[:2])
        max_retrieval_rounds = max(2, self.max_tool_rounds + 1)
        context_name = context_id or f"subgoal_{subgoal_index}"
        retrieval_history: list[dict[str, object]] = []
        system_prompt = (
            "You are GenAgent's autonomous retrieval controller for CodeQL synthesis. "
            "This stage is retrieval only. "
            "Decide whether more knowledge is needed and select one retrieval tool at a time. "
            "Do not generate CodeQL query text in this stage. "
            "Return one JSON object only."
        )
        for tool_round in range(max_retrieval_rounds):
            self._log(
                "RETRIEVING",
                "gen_agent",
                "Autonomous retrieval round started.",
                round_id=round_id,
                subgoal_index=subgoal_index,
                tool_round=tool_round,
            )
            user_prompt = self._build_retrieval_prompt(
                subgoal=subgoal,
                subgoal_index=subgoal_index,
                total_subgoals=total_subgoals,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                local_bundle=local_bundle,
                aggregate_bundle=aggregate_bundle,
                api_names=api_names,
                tool_result=tool_result,
                tool_round=tool_round,
                context_label=context_name,
                retrieval_history=retrieval_history,
            )
            try:
                payload, completion = self.llm_client.complete_json(system_prompt, user_prompt, temperature=0.0)
            except Exception as exc:
                traces.append(f"{context_name}_agentic_retrieval_failed: {_trim(str(exc), 500)}")
                self._log(
                    "TOOL_SKIPPED",
                    "gen_agent",
                    "Autonomous retrieval failed; falling back to deterministic retrieval.",
                    round_id=round_id,
                    context=context_name,
                    error=_trim(str(exc), 240),
                )
                break
            action = str(payload.get("action", "done")).strip().lower() or "done"
            traces.append(f"{context_name}_retrieval_round_{tool_round}: action={action}")
            traces.append(f"{context_name}_retrieval_raw_{tool_round}: {_trim(completion.text, 800)}")
            if action in {"done", "stop", "skip", "advance"}:
                missing_sources = self._missing_preferred_sources(subgoal.source_preferences, local_bundle)
                if (
                    action == "done"
                    and missing_sources
                    and tool_round < max_retrieval_rounds - 1
                    and len(self._bundle_source_coverage(local_bundle)) < min(2, len(subgoal.source_preferences))
                ):
                    tool_result = (
                        "warning: retrieval coverage is still narrow. "
                        f"Preferred sources still missing: {', '.join(missing_sources)}. "
                        "Do not stop yet; diversify retrieval."
                    )
                    traces.append(f"{context_name}_retrieval_done_blocked_round_{tool_round}: missing={','.join(missing_sources)}")
                    continue
                traces.append(f"{context_name}_retrieval_done_round_{tool_round}")
                self._log(
                    "RETRIEVAL_DONE",
                    "gen_agent",
                    "Autonomous retrieval finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    symbols=len(local_bundle.symbols),
                    examples=len(local_bundle.examples),
                    meta_operations=len(local_bundle.meta_operations),
                    docs=len(local_bundle.docs),
                )
                break
            lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
            if action.startswith("lookup_") and self._is_redundant_retrieval_request(retrieval_history, action, lookup_query):
                tool_result = (
                    f"warning: repeated {action} with the same query already returned results. "
                    "Choose a different source type or a more specific query."
                )
                traces.append(f"{context_name}_retrieval_redundant_round_{tool_round}: action={action} query={_trim(lookup_query, 180)}")
                continue
            if action == "lookup_symbol":
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous symbol lookup.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    query=_trim(lookup_query, 180),
                )
                records = self.retriever.lookup_symbol(lookup_query, rule.language, top_k=max(3, top_k))
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(symbols=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(symbols=records))
                tool_result = self._format_symbol_lookup(lookup_query, records)
                traces.append(f"lookup_symbol: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": " ".join(lookup_query.lower().split()), "matches": len(records)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous symbol lookup finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    matches=len(records),
                )
                continue
            if action == "lookup_example":
                seed_symbols = [record.name for record in local_bundle.symbols[:6]] or api_names[:6]
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous example lookup.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    query=_trim(lookup_query, 180),
                )
                records = self.retriever.lookup_examples(lookup_query, rule.language, top_k=max(2, min(4, top_k)), seed_symbols=seed_symbols)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(examples=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(examples=records))
                tool_result = self._format_example_lookup(lookup_query, records)
                traces.append(f"lookup_example: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": " ".join(lookup_query.lower().split()), "matches": len(records)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous example lookup finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    matches=len(records),
                )
                continue
            if action == "lookup_doc":
                seed_symbols = [record.name for record in local_bundle.symbols[:6]] or api_names[:6]
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous doc lookup.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    query=_trim(lookup_query, 180),
                )
                records = self.retriever.lookup_docs(lookup_query, rule.language, top_k=max(2, min(4, top_k)), seed_symbols=seed_symbols)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(docs=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(docs=records))
                tool_result = self._format_doc_lookup(lookup_query, records)
                traces.append(f"lookup_doc: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": " ".join(lookup_query.lower().split()), "matches": len(records)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous doc lookup finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    matches=len(records),
                )
                continue
            if action == "lookup_meta_operation":
                seed_symbols = [record.name for record in local_bundle.symbols[:6]] or api_names[:6]
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous meta-operation lookup.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    query=_trim(lookup_query, 180),
                )
                records = self.retriever.lookup_meta_operations(
                    lookup_query,
                    rule.language,
                    top_k=max(2, min(4, top_k)),
                    seed_symbols=seed_symbols,
                )
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(meta_operations=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(meta_operations=records))
                tool_result = self._format_meta_operation_lookup(lookup_query, records)
                traces.append(f"lookup_meta_operation: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": " ".join(lookup_query.lower().split()), "matches": len(records)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous meta-operation lookup finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    matches=len(records),
                )
                continue
            if action == "lookup_import":
                seed_symbols = [record.name for record in local_bundle.symbols[:6]] or api_names[:6]
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous import lookup.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    query=_trim(lookup_query, 180),
                )
                imports = self.retriever.lookup_imports(lookup_query, rule.language, top_k=max(3, top_k), seed_symbols=seed_symbols)
                tool_result = self._format_import_lookup(lookup_query, imports)
                traces.append(f"lookup_import: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": " ".join(lookup_query.lower().split()), "matches": len(imports)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous import lookup finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    matches=len(imports),
                )
                continue
            if action == "search_compile_error":
                compile_error = str(payload.get("compile_error", "")).strip() or last_compile_error or "\n".join(feedback.compile_errors)
                if not compile_error:
                    compile_error = "No compile error available."
                self._log(
                    "TOOL_REQUEST",
                    "gen_agent",
                    "Running autonomous compile-error search.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                )
                compile_help = self.retriever.search_compile_error(compile_error, rule.language, top_k=max(3, top_k))
                repair_bundle = compile_help["bundle"]
                local_bundle = _merge_bundle(local_bundle, repair_bundle)
                aggregate_bundle = _merge_bundle(aggregate_bundle, repair_bundle)
                tool_result = self._format_compile_help(compile_error, compile_help)
                traces.append(f"search_compile_error: {_trim(tool_result, 700)}")
                retrieval_history.append({"action": action, "query": "compile_error", "matches": len(repair_bundle.symbols) + len(repair_bundle.examples) + len(repair_bundle.meta_operations) + len(repair_bundle.docs)})
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Autonomous compile-error search finished.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                )
                continue
            if action == "python_tool":
                if self.sandbox is None:
                    tool_result = "Python tool unavailable."
                    traces.append("python_tool_unavailable")
                    self._log(
                        "TOOL_SKIPPED",
                        "gen_agent",
                        "LLM requested Python tool but sandbox is unavailable.",
                        round_id=round_id,
                        context=context_name,
                        tool_round=tool_round,
                    )
                    continue
                python_code = str(payload.get("python_code", "")).strip()
                if not python_code:
                    traces.append(f"{context_name}_retrieval_missing_python_code")
                    break
                self._log(
                    "TOOL_RUNNING",
                    "gen_agent",
                    "Running autonomous Python tool.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                )
                sandbox_result = self.sandbox.run(python_code)
                tool_result = (
                    f"success={sandbox_result.success}\n"
                    f"stdout:\n{_trim(sandbox_result.stdout, 1200)}\n"
                    f"stderr:\n{_trim(sandbox_result.stderr, 1200)}\n"
                    f"globals:\n{_trim(str(sandbox_result.globals_dump), 800)}"
                )
                traces.append(f"python_tool_round_{tool_round}: {_trim(tool_result, 1200)}")
                self._log(
                    "TOOL_DONE",
                    "gen_agent",
                    "Finished autonomous Python tool run.",
                    round_id=round_id,
                    context=context_name,
                    tool_round=tool_round,
                    success=sandbox_result.success,
                )
                continue
            traces.append(f"{context_name}_retrieval_invalid_action_{tool_round}: {action}")
            self._log(
                "TOOL_SKIPPED",
                "gen_agent",
                "Autonomous retrieval returned unsupported action.",
                round_id=round_id,
                context=context_name,
                tool_round=tool_round,
                action=action,
            )
            break
        return local_bundle, traces

    def _retrieve_for_subgoal(
        self,
        subgoal: Subgoal,
        rule: RuleSpec,
        feedback: ValidationFeedback,
        api_names: list[str],
        top_k: int,
    ) -> KnowledgeBundle:
        preferred_kinds = ["class", "predicate", "member_predicate"]
        retrieval_query = " ".join(
            [
                rule.title,
                rule.description,
                subgoal.goal,
                subgoal.success_criteria,
                *subgoal.retrieval_hints[:8],
                *api_names[:8],
                *feedback.failed_case_summaries[:4],
            ]
        )
        seed_records = self.retriever.lookup_symbol(
            " ".join([subgoal.goal, *subgoal.retrieval_hints[:6], *api_names[:6]]),
            rule.language,
            top_k=max(3, top_k),
        )
        seed_symbols = [record.name for record in seed_records]
        bundle = KnowledgeBundle()
        if "symbols" in subgoal.source_preferences:
            bundle.symbols = self.retriever.retrieve_symbols(
                retrieval_query,
                rule.language,
                top_k=top_k,
                exact_terms=api_names + subgoal.retrieval_hints[:4],
                preferred_kinds=preferred_kinds,
            )
            if bundle.symbols:
                seed_symbols = [record.name for record in bundle.symbols]
        if "meta_operations" in subgoal.source_preferences:
            bundle.meta_operations = self.retriever.retrieve_meta_operations(
                retrieval_query,
                rule.language,
                top_k=top_k,
                seed_symbols=seed_symbols,
            )
        if "examples" in subgoal.source_preferences:
            bundle.examples = self.retriever.retrieve_examples(
                retrieval_query,
                rule.language,
                top_k=top_k,
                seed_symbols=seed_symbols,
            )
        if "docs" in subgoal.source_preferences:
            bundle.docs = self.retriever.retrieve_docs(
                retrieval_query,
                rule.language,
                top_k=top_k,
                seed_symbols=seed_symbols,
            )
        return bundle

    def _llm_execute_subgoal(
        self,
        subgoal: Subgoal,
        subgoal_index: int,
        total_subgoals: int,
        round_id: int,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        current_query_text: str,
        current_imports: list[str],
        current_symbols: list[str],
        local_bundle: KnowledgeBundle,
        aggregate_bundle: KnowledgeBundle,
        api_names: list[str],
    ) -> tuple[str, list[str], list[str], list[str], KnowledgeBundle]:
        traces = [f"subgoal_{subgoal_index}_start: {subgoal.goal}"]
        accepted_query = current_query_text
        accepted_imports = list(current_imports)
        accepted_symbols = list(current_symbols)
        tool_result = "none"
        last_compile_error = ""
        system_prompt = (
            "You are GenAgent for CodeQL query synthesis. "
            "Work on one subgoal at a time. "
            "Use retrieval tools when you need exact CodeQL APIs, imports, or examples. "
            "When you provide query_text, the system will compile-check it automatically. "
            "Return one JSON object only."
        )
        for tool_round in range(self.max_tool_rounds + 3):
            self._log(
                "GENERATING",
                "gen_agent",
                "Subgoal reasoning round started.",
                round_id=round_id,
                subgoal_index=subgoal_index,
                tool_round=tool_round,
            )
            user_prompt = self._build_subgoal_prompt(
                subgoal=subgoal,
                subgoal_index=subgoal_index,
                total_subgoals=total_subgoals,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                previous_query=previous_query,
                accepted_query=accepted_query,
                local_bundle=local_bundle,
                aggregate_bundle=aggregate_bundle,
                api_names=api_names,
                tool_result=tool_result,
                tool_round=tool_round,
            )
            payload, completion = self.llm_client.complete_json(system_prompt, user_prompt)
            action = str(payload.get("action", "update_query")).strip().lower() or "update_query"
            if action == "generate_query" or action == "advance":
                action = "update_query"
            traces.append(f"subgoal_{subgoal_index}_round_{tool_round}: action={action}")
            traces.append(f"subgoal_{subgoal_index}_raw_{tool_round}: {_trim(completion.text, 800)}")
            if action == "lookup_symbol":
                lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
                records = self.retriever.lookup_symbol(lookup_query, rule.language, top_k=5)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(symbols=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(symbols=records))
                tool_result = self._format_symbol_lookup(lookup_query, records)
                traces.append(f"lookup_symbol: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Symbol lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "lookup_example":
                lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
                seed_symbols = accepted_symbols or [record.name for record in local_bundle.symbols[:6]]
                records = self.retriever.lookup_examples(lookup_query, rule.language, top_k=3, seed_symbols=seed_symbols)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(examples=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(examples=records))
                tool_result = self._format_example_lookup(lookup_query, records)
                traces.append(f"lookup_example: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Example lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "lookup_doc":
                lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
                seed_symbols = accepted_symbols or [record.name for record in local_bundle.symbols[:6]]
                records = self.retriever.lookup_docs(lookup_query, rule.language, top_k=3, seed_symbols=seed_symbols)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(docs=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(docs=records))
                tool_result = self._format_doc_lookup(lookup_query, records)
                traces.append(f"lookup_doc: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Doc lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "lookup_meta_operation":
                lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
                seed_symbols = accepted_symbols or [record.name for record in local_bundle.symbols[:6]]
                records = self.retriever.lookup_meta_operations(lookup_query, rule.language, top_k=3, seed_symbols=seed_symbols)
                local_bundle = _merge_bundle(local_bundle, KnowledgeBundle(meta_operations=records))
                aggregate_bundle = _merge_bundle(aggregate_bundle, KnowledgeBundle(meta_operations=records))
                tool_result = self._format_meta_operation_lookup(lookup_query, records)
                traces.append(f"lookup_meta_operation: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Meta-operation lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "lookup_import":
                lookup_query = str(payload.get("lookup_query", "")).strip() or subgoal.goal
                seed_symbols = accepted_symbols or [record.name for record in local_bundle.symbols[:6]]
                imports = self.retriever.lookup_imports(lookup_query, rule.language, top_k=5, seed_symbols=seed_symbols)
                tool_result = self._format_import_lookup(lookup_query, imports)
                traces.append(f"lookup_import: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Import lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "search_compile_error":
                compile_error = str(payload.get("compile_error", "")).strip() or last_compile_error or "\n".join(feedback.compile_errors)
                if not compile_error:
                    compile_error = "No compile error available."
                compile_help = self.retriever.search_compile_error(compile_error, rule.language, top_k=5)
                repair_bundle = compile_help["bundle"]
                local_bundle = _merge_bundle(local_bundle, repair_bundle)
                aggregate_bundle = _merge_bundle(aggregate_bundle, repair_bundle)
                tool_result = self._format_compile_help(compile_error, compile_help)
                traces.append(f"search_compile_error: {_trim(tool_result, 500)}")
                self._log("TOOL_DONE", "gen_agent", "Compile-error knowledge lookup finished.", round_id=round_id, subgoal_index=subgoal_index)
                continue
            if action == "python_tool":
                if self.sandbox is None:
                    tool_result = "Python tool unavailable."
                    traces.append("python_tool_unavailable")
                    self._log("TOOL_SKIPPED", "gen_agent", "LLM requested Python tool but sandbox is unavailable.", round_id=round_id, subgoal_index=subgoal_index)
                    continue
                python_code = str(payload.get("python_code", "")).strip()
                if not python_code:
                    raise LLMResponseError("LLM requested python_tool without code.")
                self._log("TOOL_RUNNING", "gen_agent", "Running Python tool requested by LLM.", round_id=round_id, subgoal_index=subgoal_index)
                sandbox_result = self.sandbox.run(python_code)
                tool_result = (
                    f"success={sandbox_result.success}\n"
                    f"stdout:\n{_trim(sandbox_result.stdout, 1200)}\n"
                    f"stderr:\n{_trim(sandbox_result.stderr, 1200)}\n"
                    f"globals:\n{_trim(str(sandbox_result.globals_dump), 800)}"
                )
                traces.append(f"python_tool_round_{tool_round}: {_trim(tool_result, 1200)}")
                self._log("TOOL_DONE", "gen_agent", "Finished Python tool run.", round_id=round_id, subgoal_index=subgoal_index, success=sandbox_result.success)
                continue
            proposed_query = _strip_code_fence(str(payload.get("query_text", "")).strip())
            if not proposed_query:
                if accepted_query:
                    return accepted_query, accepted_imports, accepted_symbols, traces, aggregate_bundle
                raise LLMResponseError(f"LLM did not provide query_text for subgoal {subgoal_index}.")
            proposed_imports = _safe_list(payload.get("imports"), limit=8) or _extract_query_imports(proposed_query)
            proposed_symbols = _safe_list(payload.get("referenced_symbols"), limit=12)
            if not proposed_symbols:
                proposed_symbols = accepted_symbols or [record.name for record in aggregate_bundle.symbols[:8]]
            if self.enable_compile_in_loop and self.executor is not None:
                compile_result = self._compile_candidate_in_loop(
                    rule=rule,
                    round_id=round_id,
                    subgoal_index=subgoal_index,
                    tool_round=tool_round,
                    query_text=proposed_query,
                )
                if compile_result.success:
                    accepted_query = proposed_query
                    accepted_imports = proposed_imports
                    accepted_symbols = proposed_symbols
                    tool_result = "compile_check: success"
                    traces.append(f"compile_check_success_subgoal_{subgoal_index}_round_{tool_round}")
                    self._log("COMPILE_OK", "gen_agent", "Compile-in-loop check succeeded.", round_id=round_id, subgoal_index=subgoal_index, tool_round=tool_round)
                    return accepted_query, accepted_imports, accepted_symbols, traces, aggregate_bundle
                last_compile_error = compile_result.stderr.strip() or compile_result.stdout.strip()
                compile_help = self.retriever.search_compile_error(last_compile_error, rule.language, top_k=5)
                repair_bundle = compile_help["bundle"]
                local_bundle = _merge_bundle(local_bundle, repair_bundle)
                aggregate_bundle = _merge_bundle(aggregate_bundle, repair_bundle)
                tool_result = self._format_compile_help(last_compile_error, compile_help)
                traces.append(f"compile_check_failed_subgoal_{subgoal_index}_round_{tool_round}: {_trim(last_compile_error, 500)}")
                self._log(
                    "COMPILE_FAILED",
                    "gen_agent",
                    "Compile-in-loop check failed; continuing subgoal repair.",
                    round_id=round_id,
                    subgoal_index=subgoal_index,
                    tool_round=tool_round,
                    stderr=_trim(_normalize_message(last_compile_error), 1200),
                )
                continue
            accepted_query = proposed_query
            accepted_imports = proposed_imports
            accepted_symbols = proposed_symbols
            return accepted_query, accepted_imports, accepted_symbols, traces, aggregate_bundle
        if accepted_query:
            return accepted_query, accepted_imports, accepted_symbols, traces, aggregate_bundle
        raise LLMResponseError(f"Subgoal {subgoal_index} exhausted tool rounds without a compilable query.")

    def _build_subgoal_prompt(
        self,
        subgoal: Subgoal,
        subgoal_index: int,
        total_subgoals: int,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        accepted_query: str,
        local_bundle: KnowledgeBundle,
        aggregate_bundle: KnowledgeBundle,
        api_names: list[str],
        tool_result: str,
        tool_round: int,
    ) -> str:
        return (
            "Output schema:\n"
            "{\n"
            '  "action": "lookup_symbol" | "lookup_example" | "lookup_doc" | "lookup_meta_operation" | "lookup_import" | "search_compile_error" | "python_tool" | "update_query",\n'
            '  "reasoning_summary": "short string",\n'
            '  "lookup_query": "optional short query for retrieval tools",\n'
            '  "compile_error": "optional compile error text when using search_compile_error",\n'
            '  "python_code": "optional python snippet using Path and ALLOWED_ROOT only",\n'
            '  "query_text": "optional full CodeQL query text without markdown fences",\n'
            '  "imports": ["cpp"],\n'
            '  "referenced_symbols": ["FunctionCall", "Variable"]\n'
            "}\n\n"
            "Rules:\n"
            "- Work on the current subgoal only.\n"
            "- Use retrieval tools whenever exact CodeQL APIs, imports, or examples are uncertain.\n"
            "- Use lookup_doc or lookup_meta_operation when the current subgoal needs library semantics or reusable analysis patterns.\n"
            "- Avoid repeating the same retrieval action and query when it already returned useful results.\n"
            "- If you only looked up symbols, diversify into docs, examples, or meta operations before finalizing a complex query.\n"
            "- If you return query_text, the system will compile-check it automatically.\n"
            "- Prefer exact predicates, classes, and imports supported by the retrieved knowledge.\n"
            "- Avoid inventing CodeQL API names.\n\n"
            f"Current subgoal ({subgoal_index}/{total_subgoals}): {subgoal.goal}\n"
            f"Success criteria: {subgoal.success_criteria}\n"
            f"Preferred sources: {', '.join(subgoal.source_preferences)}\n"
            f"Retrieval hints: {', '.join(subgoal.retrieval_hints) or 'none'}\n\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            f"Candidate API names: {', '.join(api_names) or 'none'}\n\n"
            f"{_format_case_block(test_suite.positive_cases, 'Positive cases', limit=2)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=2)}\n\n"
            f"Validation feedback:\n{_format_feedback(feedback)}\n\n"
            f"Previous query:\n```ql\n{_trim(previous_query.query_text, 1400) if previous_query else 'none'}\n```\n\n"
            f"Accepted query draft:\n```ql\n{_trim(accepted_query, 1800) if accepted_query else 'none'}\n```\n\n"
            f"Current subgoal knowledge:\n{_format_bundle(local_bundle)}\n\n"
            f"Accumulated knowledge:\n{_format_bundle(aggregate_bundle)}\n\n"
            f"Tool round: {tool_round}\n"
            f"Latest tool result:\n{tool_result or 'none'}"
        )

    def _compile_candidate_in_loop(
        self,
        rule: RuleSpec,
        round_id: int,
        subgoal_index: int,
        tool_round: int,
        query_text: str,
    ):
        output_dir = self.executor.output_dir(rule.language, rule)
        query_path = output_dir / f"gen_round_{round_id}_subgoal_{subgoal_index}_tool_{tool_round}.ql"
        query_path.write_text(query_text, encoding="utf-8")
        self._log("COMPILING", "gen_agent", "Compile-in-loop check started.", round_id=round_id, subgoal_index=subgoal_index, tool_round=tool_round, query_path=query_path)
        return self.executor.compile_query(query_path)

    def _build_retrieval_prompt(
        self,
        subgoal: Subgoal,
        subgoal_index: int,
        total_subgoals: int,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        local_bundle: KnowledgeBundle,
        aggregate_bundle: KnowledgeBundle,
        api_names: list[str],
        tool_result: str,
        tool_round: int,
        context_label: str,
        retrieval_history: list[dict[str, object]],
    ) -> str:
        coverage = ", ".join(self._bundle_source_coverage(local_bundle)) or "none"
        missing_sources = ", ".join(self._missing_preferred_sources(subgoal.source_preferences, local_bundle)) or "none"
        return (
            "Output schema:\n"
            "{\n"
            '  "action": "lookup_symbol" | "lookup_example" | "lookup_doc" | "lookup_meta_operation" | "lookup_import" | "search_compile_error" | "python_tool" | "done",\n'
            '  "reasoning_summary": "short string",\n'
            '  "lookup_query": "optional short lookup query",\n'
            '  "compile_error": "optional compile error text when using search_compile_error",\n'
            '  "python_code": "optional python snippet using Path and ALLOWED_ROOT only"\n'
            "}\n\n"
            "Rules:\n"
            "- This stage is retrieval only. Do not write query_text.\n"
            "- Choose one tool action at a time or return done when knowledge is sufficient.\n"
            "- Source preferences are hints, not hard constraints.\n"
            "- Prefer exact CodeQL symbols, imports, examples, docs, and meta operations over guessing.\n"
            "- If you need exact source locations, prefer lookup_symbol, lookup_example, lookup_doc, or lookup_meta_operation because results include source paths.\n\n"
            "- Avoid repeating the same lookup action with the same query if it already returned useful results.\n"
            "- If you already have symbols, diversify into examples, docs, or meta operations before finishing when those source types are still missing.\n"
            "- If preferred sources are still missing, do not return done unless retrieval is clearly exhausted.\n\n"
            f"Context: {context_label}\n"
            f"Current subgoal ({subgoal_index}/{total_subgoals}): {subgoal.goal}\n"
            f"Success criteria: {subgoal.success_criteria}\n"
            f"Preferred sources: {', '.join(subgoal.source_preferences)}\n"
            f"Current source coverage: {coverage}\n"
            f"Missing preferred sources: {missing_sources}\n"
            f"Retrieval hints: {', '.join(subgoal.retrieval_hints) or 'none'}\n\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            f"Candidate API names: {', '.join(api_names) or 'none'}\n\n"
            f"{_format_case_block(test_suite.positive_cases, 'Positive cases', limit=1, source_chars=500)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=1, source_chars=500)}\n\n"
            f"Validation feedback:\n{_format_feedback(feedback)}\n\n"
            f"Local retrieved knowledge so far:\n{_format_bundle(local_bundle)}\n\n"
            f"Accumulated knowledge so far:\n{_format_bundle(aggregate_bundle)}\n\n"
            f"Recent retrieval history:\n{self._format_retrieval_history(retrieval_history)}\n\n"
            f"Tool round: {tool_round}\n"
            f"Latest tool result:\n{tool_result or 'none'}"
        )

    def _format_symbol_lookup(self, lookup_query: str, records: list[object]) -> str:
        if not records:
            return f"lookup_symbol({lookup_query}): no matches"
        lines = [f"lookup_symbol({lookup_query}):"]
        for record in records[:5]:
            lines.append(
                f"- {record.qualified_name or record.name} [{record.kind}] "
                f"signature={_trim(record.signature, 140)} "
                f"source={record.source_file or 'unknown'} "
                f"comments={_trim(record.comments, 180)}"
            )
        return "\n".join(lines)

    def _format_example_lookup(self, lookup_query: str, records: list[object]) -> str:
        if not records:
            return f"lookup_example({lookup_query}): no matches"
        lines = [f"lookup_example({lookup_query}):"]
        for record in records[:3]:
            lines.append(f"- path={record.reference_path} imports={', '.join(record.imports[:6]) or 'none'}")
            lines.append("```ql")
            lines.append(_trim(record.query_text, 700))
            lines.append("```")
        return "\n".join(lines)

    def _format_doc_lookup(self, lookup_query: str, records: list[object]) -> str:
        if not records:
            return f"lookup_doc({lookup_query}): no matches"
        lines = [f"lookup_doc({lookup_query}):"]
        for record in records[:3]:
            lines.append(
                f"- title={record.title} section={record.section or 'none'} "
                f"path={record.source_url_or_path or 'unknown'}"
            )
            lines.append(_trim(record.chunk_text, 280))
        return "\n".join(lines)

    def _format_meta_operation_lookup(self, lookup_query: str, records: list[object]) -> str:
        if not records:
            return f"lookup_meta_operation({lookup_query}): no matches"
        lines = [f"lookup_meta_operation({lookup_query}):"]
        for record in records[:4]:
            stage = getattr(record.query_stage, "value", str(record.query_stage))
            lines.append(
                f"- op={_trim(record.meta_op, 120)} stage={stage} "
                f"path={record.reference_path or 'unknown'} symbols={', '.join(record.used_symbols[:6]) or 'none'}"
            )
            lines.append(_trim(record.meta_impl, 240))
        return "\n".join(lines)

    def _format_import_lookup(self, lookup_query: str, imports: list[dict[str, object]]) -> str:
        if not imports:
            return f"lookup_import({lookup_query}): no import candidates"
        lines = [f"lookup_import({lookup_query}):"]
        for item in imports[:5]:
            example_paths = ", ".join(item.get("example_paths", [])[:3]) or "none"
            doc_titles = ", ".join(item.get("doc_titles", [])[:3]) or "none"
            lines.append(
                f"- import {item.get('import')} support={item.get('support', 0)} "
                f"examples={example_paths} docs={doc_titles}"
            )
        return "\n".join(lines)

    def _format_compile_help(self, compile_error: str, compile_help: dict[str, object]) -> str:
        bundle = compile_help["bundle"]
        imports = compile_help["imports"]
        return (
            "compile_error:\n"
            f"{_trim(compile_error, 1200)}\n\n"
            "compile_help_bundle:\n"
            f"{_format_bundle(bundle)}\n\n"
            "import_candidates:\n"
            f"{self._format_import_lookup('compile_error', imports)}"
        )

    def _llm_generate(
        self,
        plan: SubgoalPlan,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        bundle: KnowledgeBundle,
        api_names: list[str],
    ) -> tuple[CandidateQuery, list[str]]:
        traces = [f"llm_model: {self.llm_client.model}"]
        system_prompt = (
            "You are GenAgent for CodeQL query synthesis. "
            "Generate a compilable CodeQL query from the rule, tests, retrieved knowledge, and feedback. "
            "Prefer precise where-clause constraints over broad API-only matching. "
            "You may request one small Python analysis tool run before producing the final query. "
            "Return one JSON object only."
        )
        tool_result = ""
        for tool_round in range(self.max_tool_rounds + 1):
            self._log("GENERATING", "gen_agent", "LLM generation round started.", tool_round=tool_round)
            user_prompt = self._build_generation_prompt(
                plan=plan,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                previous_query=previous_query,
                bundle=bundle,
                api_names=api_names,
                tool_result=tool_result,
                tool_round=tool_round,
            )
            payload, completion = self.llm_client.complete_json(system_prompt, user_prompt)
            action = str(payload.get("action", "generate_query")).strip() or "generate_query"
            traces.append(f"llm_generation_round_{tool_round}: action={action}")
            traces.append(f"llm_generation_raw_{tool_round}: {_trim(completion.text, 800)}")
            self._log("GENERATING", "gen_agent", "LLM generation round completed.", tool_round=tool_round, action=action)
            if action == "python_tool" and tool_round < self.max_tool_rounds:
                if self.sandbox is None:
                    tool_result = "Python tool unavailable."
                    traces.append("python_tool_unavailable")
                    self._log("TOOL_SKIPPED", "gen_agent", "LLM requested Python tool but sandbox is unavailable.", tool_round=tool_round)
                    continue
                python_code = str(payload.get("python_code", "")).strip()
                if not python_code:
                    raise LLMResponseError("LLM requested python_tool without code.")
                self._log("TOOL_RUNNING", "gen_agent", "Running Python tool requested by LLM.", tool_round=tool_round)
                sandbox_result = self.sandbox.run(python_code)
                tool_result = (
                    f"success={sandbox_result.success}\n"
                    f"stdout:\n{_trim(sandbox_result.stdout, 1200)}\n"
                    f"stderr:\n{_trim(sandbox_result.stderr, 1200)}\n"
                    f"globals:\n{_trim(str(sandbox_result.globals_dump), 800)}"
                )
                traces.append(f"python_tool_round_{tool_round}: {_trim(tool_result, 1200)}")
                self._log("TOOL_DONE", "gen_agent", "Finished Python tool run.", tool_round=tool_round, success=sandbox_result.success)
                continue
            candidate = self._candidate_from_llm_payload(payload, bundle=bundle, previous_query=previous_query)
            return candidate, traces
        raise LLMResponseError("LLM generation exhausted tool rounds without producing a query.")

    def _build_generation_prompt(
        self,
        plan: SubgoalPlan,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        bundle: KnowledgeBundle,
        api_names: list[str],
        tool_result: str,
        tool_round: int,
    ) -> str:
        plan_summary = "\n".join(
            f"- {subgoal.goal} | success={subgoal.success_criteria} | hints={', '.join(subgoal.retrieval_hints[:6]) or 'none'}"
            for subgoal in plan.subgoals
        )
        return (
            "Output schema:\n"
            "{\n"
            '  "action": "generate_query" or "python_tool",\n'
            '  "reasoning_summary": "short string",\n'
            '  "python_code": "optional python snippet using Path and ALLOWED_ROOT only",\n'
            '  "query_text": "complete CodeQL query text without markdown fences",\n'
            '  "imports": ["cpp"],\n'
            '  "referenced_symbols": ["FunctionCall", "malloc"]\n'
            "}\n\n"
            "Requirements:\n"
            "- Return a full CodeQL query, not a fragment.\n"
            "- Use the real rule intent from the tests, not just keyword overlap.\n"
            "- Include query metadata, imports, from/where/select, and helper predicates if needed.\n"
            "- Prefer query structures grounded in retrieved examples and symbols.\n"
            "- If you request python_tool, use it only to inspect test snippets or derive small facts. Do not use imports other than built-ins already available.\n\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            f"Candidate API names: {', '.join(api_names) or 'none'}\n"
            f"Plan notes: {plan.notes}\n"
            f"Repair focus: {plan.repair_focus}\n"
            f"Subgoals:\n{plan_summary}\n\n"
            f"{_format_case_block(test_suite.positive_cases, 'Positive cases', limit=2)}\n\n"
            f"{_format_case_block(test_suite.negative_cases, 'Negative cases', limit=2)}\n\n"
            f"Validation feedback:\n{_format_feedback(feedback)}\n\n"
            f"Previous query:\n```ql\n{_trim(previous_query.query_text, 1800) if previous_query else 'none'}\n```\n\n"
            f"Retrieved knowledge:\n{_format_bundle(bundle)}\n\n"
            f"Tool round: {tool_round}\n"
            f"Previous tool result:\n{tool_result or 'none'}"
        )

    def _candidate_from_llm_payload(
        self,
        payload: dict[str, Any],
        bundle: KnowledgeBundle,
        previous_query: CandidateQuery | None,
    ) -> CandidateQuery:
        query_text = _strip_code_fence(str(payload.get("query_text", "")).strip())
        if not query_text:
            raise LLMResponseError("LLM did not provide query_text.")
        imports = _safe_list(payload.get("imports"), limit=8)
        referenced_symbols = _safe_list(payload.get("referenced_symbols"), limit=12)
        if not referenced_symbols:
            referenced_symbols = [record.name for record in bundle.symbols[:6]]
        rationale = str(payload.get("reasoning_summary", "")).strip()
        if previous_query:
            rationale = (rationale + " Revision mode was enabled.").strip()
        return CandidateQuery(
            query_text=query_text,
            imports=imports,
            referenced_symbols=referenced_symbols,
            generation_rationale=rationale or "LLM-generated candidate query.",
        )

    def _collect_api_names(self, rule: RuleSpec, test_suite: TestSuiteSpec) -> list[str]:
        return _collect_rule_api_names(rule, test_suite)

    def _build_candidate(
        self,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        bundle: KnowledgeBundle,
        feedback: ValidationFeedback,
        previous_query: CandidateQuery | None,
        api_names: list[str],
    ) -> CandidateQuery:
        if rule.language == "cpp":
            query_text, imports, referenced_symbols = self._build_cpp_query(rule, feedback, bundle, api_names)
        else:
            query_text = self._build_fallback_query(rule)
            imports = [rule.language]
            referenced_symbols = []
        rationale = (
            f"Used {len(bundle.symbols)} symbols, {len(bundle.meta_operations)} meta operations, "
            f"{len(bundle.examples)} examples, and {_summarize_test_suite(test_suite)}"
        )
        if previous_query:
            rationale += " Revision mode was enabled."
        return CandidateQuery(
            query_text=query_text,
            imports=imports,
            referenced_symbols=referenced_symbols,
            generation_rationale=rationale,
        )

    def _build_cpp_query(
        self,
        rule: RuleSpec,
        feedback: ValidationFeedback,
        bundle: KnowledgeBundle,
        api_names: list[str],
    ) -> tuple[str, list[str], list[str]]:
        message = _normalize_message(rule.description)
        stable_api_names = [name for name in api_names if len(name) <= 40][:6]
        if stable_api_names:
            helper_lines = [f'  fc.getTarget().getName() = "{name}"' for name in stable_api_names]
            joined = " or\n".join(helper_lines)
            helper_predicate = (
                "predicate isTargetCall(FunctionCall fc) {\n"
                f"{joined}\n"
                "}\n\n"
            )
            extra_comment = ""
            if feedback.false_positives or feedback.false_negatives:
                extra_comment = "// Revision guidance: refine structural constraints based on failed cases.\n"
            query_text = (
                "/**\n"
                f" * @name {rule.title}\n"
                f" * @description {message}\n"
                " * @kind problem\n"
                f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
                " * @problem.severity warning\n"
                " */\n\n"
                "import cpp\n\n"
                f"{extra_comment}"
                f"{helper_predicate}"
                "from FunctionCall target\n"
                "where\n"
                "  isTargetCall(target)\n"
                f"select target, \"{message or 'Potential rule violation detected.'}\"\n"
            )
            return query_text, ["cpp"], ["FunctionCall", *stable_api_names]
        class_hint = self._choose_cpp_class_hint(rule.description, bundle)
        query_text = (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            "import cpp\n\n"
            f"from {class_hint} target\n"
            "where\n"
            "  target.fromSource()\n"
            f"select target, \"{message or 'Potential rule violation detected.'}\"\n"
        )
        return query_text, ["cpp"], [class_hint]

    def _choose_cpp_class_hint(self, description: str, bundle: KnowledgeBundle) -> str:
        lowered = description.lower()
        if "for loop" in lowered:
            return "ForStmt"
        if "if" in lowered and "condition" in lowered:
            return "IfStmt"
        if "assignment" in lowered:
            return "AssignExpr"
        if "struct" in lowered:
            return "Struct"
        known_classes = [record.name for record in bundle.symbols if record.kind == "class"]
        for preferred in ("FunctionCall", "Function", "Variable", "Expr", "Stmt"):
            if preferred in known_classes:
                return preferred
        return "Function"

    def _build_fallback_query(self, rule: RuleSpec) -> str:
        message = _normalize_message(rule.description)
        return (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id {rule.language}/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            f"import {rule.language}\n"
        )

    def _log(self, status: str, step: str, message: str, **fields: object) -> None:
        if self.reporter is not None:
            self.reporter.log(status, step, message, **fields)


class ValidAgent:
    def __init__(
        self,
        retriever: UnifiedRetriever,
        executor: CodeQLExecutor,
        config: RunConfig,
        llm_client: LLMClient | None = None,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self.retriever = retriever
        self.executor = executor
        self.config = config
        self.llm_client = llm_client
        self.reporter = reporter

    def validate(
        self,
        candidate: CandidateQuery,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        round_id: int,
    ) -> ValidationReport:
        self._log("VALIDATING", "valid_agent", "Starting query validation.", round_id=round_id)
        if not self.config.use_real_codeql:
            return self._simulate_validation(candidate, rule, test_suite)
        query_text = candidate.query_text
        compile_errors: list[str] = []
        compile_error_history: list[str] = []
        compile_trace: list[str] = []
        final_query_path = ""
        used_compile_salvage = False
        for attempt in range(self.config.max_compile_fix_rounds + 1):
            self._log("COMPILING", "valid_agent", "Compile attempt started.", round_id=round_id, attempt=attempt)
            query_path = self.executor.materialize_query(rule, round_id, query_text, attempt=attempt)
            compile_result = self.executor.compile_query(query_path)
            final_query_path = compile_result.query_path
            if compile_result.success:
                self._log("COMPILE_OK", "valid_agent", "Compile attempt succeeded.", round_id=round_id, attempt=attempt)
                break
            error_text = compile_result.stderr.strip() or compile_result.stdout.strip()
            if not error_text:
                error_text = f"CodeQL compile failed with return code {compile_result.returncode}."
            compile_errors = [error_text]
            compile_error_history.append(error_text)
            compile_trace.append(f"repair_round_{attempt}: {' | '.join(compile_errors)}")
            self._log(
                "COMPILE_FAILED",
                "valid_agent",
                "Compile attempt failed; preparing repair.",
                round_id=round_id,
                attempt=attempt,
                stderr=_trim(_normalize_message(error_text), 1200),
            )
            bundle = self.retriever.retrieve_compilation_fixes(" ".join(compile_errors), rule.language, top_k=5)
            if self.llm_client is not None:
                try:
                    self._log("REPAIRING", "valid_agent", "Requesting LLM compile repair.", round_id=round_id, attempt=attempt)
                    query_text, rationale = self._llm_repair_query(query_text, compile_errors, bundle, rule)
                    compile_trace.append(f"llm_repair_round_{attempt}: {_trim(rationale, 240)}")
                    self._log("REPAIR_DONE", "valid_agent", "LLM compile repair finished.", round_id=round_id, attempt=attempt)
                    continue
                except Exception as exc:
                    compile_trace.append(f"llm_repair_failed_{attempt}: {_trim(str(exc), 300)}")
                    self._log("REPAIR_FAILED", "valid_agent", "LLM compile repair failed; trying heuristic repair.", round_id=round_id, attempt=attempt)
                    if not self.config.allow_heuristic_fallback:
                        raise
            query_text = self._repair_query(query_text, compile_errors, bundle, rule)
        else:
            if self.config.enable_compile_salvage:
                salvaged_query = self._salvage_query_for_compile(query_text, rule)
                if salvaged_query and salvaged_query != query_text:
                    compile_trace.append("compile_salvage: falling back to a conservative compilable template.")
                    self._log("REPAIRING", "valid_agent", "Trying conservative compile-salvage template.", round_id=round_id)
                    salvage_query_path = self.executor.materialize_query(
                        rule,
                        round_id,
                        salvaged_query,
                        attempt=self.config.max_compile_fix_rounds + 1,
                    )
                    salvage_result = self.executor.compile_query(salvage_query_path)
                    final_query_path = salvage_result.query_path
                    if salvage_result.success:
                        used_compile_salvage = True
                        self._log("COMPILE_OK", "valid_agent", "Compile salvage succeeded.", round_id=round_id)
                        evaluation = self.executor.evaluate_query(final_query_path, rule, test_suite)
                        diagnosis = self._diagnose(evaluation.metrics, evaluation.analysis_errors)
                        next_action = NextAction.STOP if not evaluation.failed_cases else NextAction.REPLAN_AND_REGENERATE
                        return ValidationReport(
                            compile_success=True,
                            compile_fix_rounds=len(compile_trace),
                            compile_repair_trace=compile_trace,
                            test_metrics=evaluation.metrics,
                            failed_cases=evaluation.failed_cases,
                            diagnosis_labels=diagnosis,
                            next_action=next_action,
                            query_path=final_query_path,
                            final_query_text=salvaged_query,
                            case_result_counts=evaluation.case_result_counts,
                            analysis_errors=evaluation.analysis_errors,
                            compile_errors=[],
                            compile_error_history=compile_error_history,
                            used_compile_salvage=used_compile_salvage,
                        )
                    error_text = salvage_result.stderr.strip() or salvage_result.stdout.strip()
                    if not error_text:
                        error_text = f"CodeQL compile salvage failed with return code {salvage_result.returncode}."
                    compile_errors = [error_text]
                    compile_error_history.append(error_text)
                    self._log(
                        "COMPILE_FAILED",
                        "valid_agent",
                        "Compile salvage failed.",
                        round_id=round_id,
                        stderr=_trim(_normalize_message(error_text), 1200),
                    )
            else:
                compile_trace.append("compile_salvage_disabled: conservative compile-salvage is disabled for main evaluation.")
            return ValidationReport(
                compile_success=False,
                compile_fix_rounds=self.config.max_compile_fix_rounds,
                compile_repair_trace=compile_trace,
                test_metrics={"tp": 0, "fp": 0, "tn": 0, "fn": 0},
                failed_cases=[case.case_id for case in test_suite.test_cases],
                diagnosis_labels=["COMPILE_ERROR"],
                next_action=NextAction.REPLAN_AND_REGENERATE,
                query_path=final_query_path,
                final_query_text=query_text,
                compile_errors=compile_error_history or compile_errors,
                compile_error_history=compile_error_history,
                used_compile_salvage=False,
            )
        evaluation = self.executor.evaluate_query(final_query_path, rule, test_suite)
        diagnosis = self._diagnose(evaluation.metrics, evaluation.analysis_errors)
        next_action = NextAction.STOP if not evaluation.failed_cases else NextAction.REPLAN_AND_REGENERATE
        self._log(
            "VALIDATION_DONE",
            "valid_agent",
            "Validation finished.",
            round_id=round_id,
            compile_success=True,
            metrics=f"tp={evaluation.metrics['tp']},fp={evaluation.metrics['fp']},tn={evaluation.metrics['tn']},fn={evaluation.metrics['fn']}",
            used_compile_salvage=used_compile_salvage,
        )
        return ValidationReport(
            compile_success=True,
            compile_fix_rounds=len(compile_trace),
            compile_repair_trace=compile_trace,
            test_metrics=evaluation.metrics,
            failed_cases=evaluation.failed_cases,
            diagnosis_labels=diagnosis,
            next_action=next_action,
            query_path=final_query_path,
            final_query_text=query_text,
            case_result_counts=evaluation.case_result_counts,
            analysis_errors=evaluation.analysis_errors,
            compile_errors=[],
            compile_error_history=compile_error_history,
            used_compile_salvage=used_compile_salvage,
        )

    def _llm_repair_query(
        self,
        query_text: str,
        compile_errors: list[str],
        bundle: KnowledgeBundle,
        rule: RuleSpec,
    ) -> tuple[str, str]:
        system_prompt = (
            "You are ValidAgent's compile-repair module for CodeQL. "
            "Repair the query so that it compiles with minimal semantic drift. "
            "Return one JSON object only."
        )
        user_prompt = (
            "Output schema:\n"
            "{\n"
            '  "repair_rationale": "short string",\n'
            '  "query_text": "full repaired CodeQL query without markdown fences"\n'
            "}\n\n"
            f"Rule title: {rule.title}\n"
            f"Rule description: {rule.description}\n"
            f"Language: {rule.language}\n"
            "Compile errors:\n"
            + "\n".join(f"- {_trim(error, 500)}" for error in compile_errors[:4])
            + "\n\nCurrent query:\n```ql\n"
            + _trim(query_text, 2500)
            + "\n```\n\nRetrieved repair knowledge:\n"
            + _format_bundle(bundle)
            + "\n\nRepair constraints:\n"
            "- Preserve the intended rule semantics if possible.\n"
            "- Fix imports, symbol names, types, and clause structure using the retrieved CodeQL knowledge.\n"
            "- Return a complete query."
        )
        payload, completion = self.llm_client.complete_json(system_prompt, user_prompt, temperature=0.0)
        repaired = _strip_code_fence(str(payload.get("query_text", "")).strip())
        if not repaired:
            raise LLMResponseError("Repair payload missing query_text.")
        rationale = str(payload.get("repair_rationale", "")).strip() or completion.text
        return repaired, rationale

    def _simulate_validation(
        self,
        candidate: CandidateQuery,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
    ) -> ValidationReport:
        compile_errors = self._synthetic_compile(candidate.query_text, rule.language)
        if compile_errors:
            return ValidationReport(
                compile_success=False,
                compile_fix_rounds=0,
                compile_repair_trace=[],
                test_metrics={"tp": 0, "fp": 0, "tn": 0, "fn": 0},
                failed_cases=[case.case_id for case in test_suite.test_cases],
                diagnosis_labels=["COMPILE_ERROR"],
                next_action=NextAction.REPLAN_AND_REGENERATE,
                final_query_text=candidate.query_text,
                compile_errors=compile_errors,
                compile_error_history=compile_errors,
                used_compile_salvage=False,
            )
        metrics, failed_cases, case_counts = self._synthetic_evaluate(candidate.query_text, rule, test_suite)
        diagnosis = self._diagnose(metrics, [])
        next_action = NextAction.STOP if not failed_cases else NextAction.REPLAN_AND_REGENERATE
        return ValidationReport(
            compile_success=True,
            compile_fix_rounds=0,
            compile_repair_trace=[],
            test_metrics=metrics,
            failed_cases=failed_cases,
            diagnosis_labels=diagnosis,
            next_action=next_action,
            final_query_text=candidate.query_text,
            case_result_counts=case_counts,
            compile_errors=[],
            compile_error_history=[],
            used_compile_salvage=False,
        )

    def build_feedback(self, report: ValidationReport, test_suite: TestSuiteSpec) -> ValidationFeedback:
        fp = [case.case_id for case in test_suite.negative_cases if case.case_id in report.failed_cases]
        fn = [case.case_id for case in test_suite.positive_cases if case.case_id in report.failed_cases]
        failed_summaries = []
        for case in test_suite.test_cases:
            if case.case_id in report.failed_cases:
                count = report.case_result_counts.get(case.case_id, 0)
                failed_summaries.append(f"{case.case_id}: {case.case_summary} alerts={count}")
        return ValidationFeedback(
            compile_status="success" if report.compile_success else "failed",
            compile_errors=report.compile_errors,
            false_positives=fp,
            false_negatives=fn,
            failed_case_summaries=failed_summaries,
            diagnosis_labels=report.diagnosis_labels,
        )

    def _repair_query(
        self,
        query_text: str,
        compile_errors: list[str],
        bundle: KnowledgeBundle,
        rule: RuleSpec,
    ) -> str:
        fixed = query_text
        error_text = " ".join(compile_errors)
        if "could not resolve type" in error_text.lower():
            fixed = re.sub(r"from\s+[A-Za-z_][A-Za-z0-9_]*\s+target", "from Function target", fixed, count=1)
        if "could not resolve module" in error_text.lower() or "could not resolve import" in error_text.lower():
            if "import cpp" not in fixed and rule.language == "cpp":
                fixed = re.sub(r"import\s+[A-Za-z0-9_.]+\n", "", fixed)
                fixed = fixed.replace("\n\n", "\n\nimport cpp\n\n", 1) if fixed.startswith("/**") else f"import cpp\n\n{fixed}"
        if "hasname" in error_text.lower() and "getname" not in fixed.lower():
            fixed = fixed.replace(".hasName(", ".getName() = ")
        if "fromsource" in error_text.lower():
            fixed = fixed.replace("\nwhere\n  target.fromSource()\n", "\n")
        if "select clause" in error_text.lower() and "select target" not in fixed:
            fixed += '\nselect target, "Generated repair."\n'
        if "Function target" in fixed and "select target" not in fixed:
            fixed += f'\nselect target, "{rule.description.replace(chr(34), chr(39))}"\n'
        return fixed

    def _salvage_query_for_compile(self, query_text: str, rule: RuleSpec) -> str:
        if rule.language != "cpp":
            return query_text
        api_names = self._extract_salvage_api_names(query_text, rule.description)
        message = _normalize_message(rule.description) or "Potential rule violation detected."
        if api_names:
            helper_lines = [f'  fc.getTarget().getName() = "{name}"' for name in api_names[:6]]
            joined = " or\n".join(helper_lines)
            helper_predicate = (
                "predicate isTargetCall(FunctionCall fc) {\n"
                f"{joined}\n"
                "}\n\n"
            )
            return (
                "/**\n"
                f" * @name {rule.title}\n"
                f" * @description {message}\n"
                " * @kind problem\n"
                f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
                " * @problem.severity warning\n"
                " */\n\n"
                "import cpp\n\n"
                f"{helper_predicate}"
                "from FunctionCall target\n"
                "where\n"
                "  isTargetCall(target)\n"
                f"select target, \"{message}\"\n"
            )
        return (
            "/**\n"
            f" * @name {rule.title}\n"
            f" * @description {message}\n"
            " * @kind problem\n"
            f" * @id cpp/{_safe_rule_id(rule.rule_id)}\n"
            " * @problem.severity warning\n"
            " */\n\n"
            "import cpp\n\n"
            "from Function target\n"
            f"select target, \"{message}\"\n"
        )

    def _extract_salvage_api_names(self, query_text: str, rule_description: str) -> list[str]:
        bracketed = re.findall(r'hasGlobalName\(\[([^\]]+)\]\)', query_text)
        names: list[str] = []
        for group in bracketed:
            names.extend(re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', group))
        if not names:
            names.extend(
                name
                for name in re.findall(r'"([A-Za-z_][A-Za-z0-9_]*)"', query_text)
                if name.lower() not in {"cpp", "warning", "reliability", "problem"}
            )
        if not names:
            names.extend(_extract_api_candidates(rule_description))
        return list(dict.fromkeys(name for name in names if len(name) <= 40))[:6]

    def _synthetic_compile(self, query_text: str, language: str) -> list[str]:
        errors: list[str] = []
        imports = re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)\s*$", query_text, flags=re.MULTILINE)
        if not imports:
            errors.append("Missing import statement.")
        if language == "cpp" and "cpp" not in imports:
            errors.append("C++ queries must import cpp.")
        if "from " not in query_text.lower():
            errors.append("Missing from clause.")
        if "select " not in query_text.lower():
            errors.append("Missing select clause.")
        return errors

    def _synthetic_evaluate(
        self,
        query_text: str,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
    ) -> tuple[dict[str, int], list[str], dict[str, int]]:
        lowered_query = query_text.lower()
        failed_cases: list[str] = []
        case_counts: dict[str, int] = {}
        tp = fp = tn = fn = 0
        needles = _extract_api_candidates(rule.description)
        for case in test_suite.test_cases:
            case_text = (
                Path(case.source_path).read_text(encoding="utf-8", errors="ignore")
                if Path(case.source_path).exists()
                else case.case_summary
            )
            predicted_positive = any(needle.lower() in case_text.lower() and needle.lower() in lowered_query for needle in needles[:8])
            case_counts[case.case_id] = 1 if predicted_positive else 0
            if case.label == "positive" and predicted_positive:
                tp += 1
            elif case.label == "positive":
                fn += 1
                failed_cases.append(case.case_id)
            elif case.label == "negative" and predicted_positive:
                fp += 1
                failed_cases.append(case.case_id)
            else:
                tn += 1
        return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}, failed_cases, case_counts

    def _diagnose(self, metrics: dict[str, int], analysis_errors: list[str]) -> list[str]:
        diagnosis: list[str] = []
        if analysis_errors:
            diagnosis.append("ANALYSIS_ERROR")
        if metrics.get("fp", 0) > 0:
            diagnosis.append("UNDER_CONSTRAINED")
        if metrics.get("fn", 0) > 0:
            diagnosis.append("OVER_CONSTRAINED")
        if not diagnosis and (metrics.get("tp", 0) == 0 and metrics.get("tn", 0) == 0):
            diagnosis.append("WRONG_TARGET_ENTITY")
        return diagnosis

    def _log(self, status: str, step: str, message: str, **fields: object) -> None:
        if self.reporter is not None:
            self.reporter.log(status, step, message, **fields)
