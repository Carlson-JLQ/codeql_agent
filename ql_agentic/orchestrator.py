from __future__ import annotations

import json
import re
from pathlib import Path

from .agents import GenAgent, PlanAgent, ValidAgent
from .codeql_executor import CodeQLExecutor
from .knowledge_base import KnowledgeBaseBuilder
from .llm import LLMClient, build_llm_client
from .models import (
    CandidateQuery,
    NextAction,
    RuleSpec,
    RunConfig,
    RunTrace,
    TestCase,
    TestSuiteSpec,
    ValidationFeedback,
)
from .progress import ProgressReporter
from .retrieval import UnifiedRetriever
from .sandbox import PythonToolSandbox


class ClosedLoopOrchestrator:
    """Closed-loop research prototype for CodeQL query synthesis."""

    def __init__(self, project_root: str | Path, llm_client: LLMClient | None = None) -> None:
        self.project_root = Path(project_root)
        self.kb_builder = KnowledgeBaseBuilder(self.project_root)
        self.llm_client = llm_client

    def run(self, rule: RuleSpec, test_suite: TestSuiteSpec, config: RunConfig) -> dict[str, object]:
        run_dir = self._prepare_run_dir(rule, config) if config.save_artifacts else None
        reporter = ProgressReporter(run_dir=run_dir, enabled=config.enable_progress_logs)
        reporter.log(
            "INIT",
            "run_start",
            "Starting closed-loop CodeQL synthesis run.",
            rule_id=rule.rule_id,
            total_cases=len(test_suite.test_cases),
            max_rounds=config.max_rounds,
        )
        kb_paths = self.kb_builder.build(language=rule.language)
        reporter.log("KB_READY", "knowledge_base", "Knowledge base is ready.", language=rule.language)
        retriever = UnifiedRetriever(kb_paths)
        sandbox = PythonToolSandbox(self.project_root) if config.enable_python_tools else None
        executor = CodeQLExecutor(self.project_root, config, reporter=reporter)
        llm_client = self.llm_client or build_llm_client(self.project_root, config)
        reporter.log(
            "AGENTS_READY",
            "agent_setup",
            "Agents and execution environment initialized.",
            llm_enabled=bool(llm_client),
            python_tools=config.enable_python_tools,
        )
        plan_agent = PlanAgent(
            llm_client=llm_client,
            allow_heuristic_fallback=config.allow_heuristic_fallback,
            reporter=reporter,
        )
        gen_agent = GenAgent(
            retriever,
            llm_client=llm_client,
            sandbox=sandbox,
            executor=executor,
            enable_compile_in_loop=config.use_real_codeql,
            max_tool_rounds=config.llm_max_tool_rounds,
            enable_agentic_retrieval=config.enable_agentic_retrieval,
            allow_heuristic_fallback=config.allow_heuristic_fallback,
            reporter=reporter,
        )
        valid_agent = ValidAgent(retriever, executor, config, llm_client=llm_client, reporter=reporter)

        feedback = ValidationFeedback()
        previous_query: CandidateQuery | None = None
        traces: list[RunTrace] = []
        stagnation = 0
        best_score = -1
        final_query = ""

        for round_id in range(1, config.max_rounds + 1):
            reporter.log("ROUND_START", "round", "Starting synthesis round.", round_id=round_id)
            plan = plan_agent.plan(rule, test_suite, round_id, previous_query=previous_query, feedback=feedback)
            candidate, bundle, tool_traces = gen_agent.generate(
                plan=plan,
                rule=rule,
                test_suite=test_suite,
                feedback=feedback,
                previous_query=previous_query,
                top_k=config.top_k,
                round_id=round_id,
            )
            reporter.log(
                "ROUND_VALIDATE",
                "round",
                "Candidate query generated; starting validation.",
                round_id=round_id,
                symbols=len(bundle.symbols),
                examples=len(bundle.examples),
            )
            report = valid_agent.validate(candidate, rule, test_suite, round_id=round_id)
            trace = RunTrace(
                round_id=round_id,
                plan=plan,
                retrieval_summary={
                    "symbols": [record.name for record in bundle.symbols],
                    "meta_operations": [record.meta_op for record in bundle.meta_operations],
                    "examples": [record.reference_path for record in bundle.examples],
                    "docs": [record.title for record in bundle.docs],
                },
                query_text=report.final_query_text or candidate.query_text,
                validation_report=report,
                tool_traces=tool_traces,
            )
            traces.append(trace)
            if run_dir is not None:
                self._write_round_artifacts(run_dir, trace)
            score = report.test_metrics["tp"] + report.test_metrics["tn"]
            final_query = report.final_query_text or candidate.query_text
            reporter.log(
                "ROUND_DONE",
                "round",
                "Finished synthesis round.",
                round_id=round_id,
                compile_success=report.compile_success,
                metrics=f"tp={report.test_metrics['tp']},fp={report.test_metrics['fp']},tn={report.test_metrics['tn']},fn={report.test_metrics['fn']}",
                next_action=report.next_action.value,
            )
            if score > best_score:
                best_score = score
                stagnation = 0
            else:
                stagnation += 1
            if report.next_action == NextAction.STOP:
                reporter.log("SUCCESS", "run_finish", "Run completed successfully.", round_id=round_id)
                result = self._result_dict("success", final_query, traces)
                if run_dir is not None:
                    self._write_final_artifacts(run_dir, rule, test_suite, result)
                return result
            if stagnation >= config.max_stagnation_rounds:
                reporter.log(
                    "STOPPED",
                    "run_finish",
                    "Stopping due to stagnation limit.",
                    stagnation=stagnation,
                    max_stagnation_rounds=config.max_stagnation_rounds,
                )
                break
            feedback = valid_agent.build_feedback(report, test_suite)
            previous_query = candidate
        reporter.log("STOPPED", "run_finish", "Run finished without full success.")
        result = self._result_dict("stopped", final_query, traces)
        if run_dir is not None:
            self._write_final_artifacts(run_dir, rule, test_suite, result)
        return result

    def _result_dict(self, status: str, query_text: str, traces: list[RunTrace]) -> dict[str, object]:
        final_used_compile_salvage = traces[-1].validation_report.used_compile_salvage if traces else False
        return {
            "status": status,
            "final_query": query_text,
            "used_compile_salvage": final_used_compile_salvage,
            "traces": [
                {
                    "round_id": trace.round_id,
                    "plan": {
                        "preferred_graph_families": trace.plan.preferred_graph_families,
                        "family_rationale": trace.plan.family_rationale,
                        "repair_focus": trace.plan.repair_focus,
                        "notes": trace.plan.notes,
                        "subgoals": [subgoal.goal for subgoal in trace.plan.subgoals],
                    },
                    "retrieval_summary": trace.retrieval_summary,
                    "validation": {
                        "compile_success": trace.validation_report.compile_success,
                        "query_path": trace.validation_report.query_path,
                        "test_metrics": trace.validation_report.test_metrics,
                        "failed_cases": trace.validation_report.failed_cases,
                        "diagnosis_labels": trace.validation_report.diagnosis_labels,
                        "case_result_counts": trace.validation_report.case_result_counts,
                        "analysis_errors": trace.validation_report.analysis_errors,
                        "used_compile_salvage": trace.validation_report.used_compile_salvage,
                        "compile_errors": trace.validation_report.compile_errors,
                        "compile_error_history": trace.validation_report.compile_error_history,
                    },
                    "tool_traces": trace.tool_traces,
                }
                for trace in traces
            ],
        }

    def _prepare_run_dir(self, rule: RuleSpec, config: RunConfig) -> Path:
        root = self.project_root / (config.output_root or config.work_dir)
        run_name = config.run_name or _slug(rule.rule_id or rule.title)
        run_dir = root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _write_round_artifacts(self, run_dir: Path, trace: RunTrace) -> None:
        round_dir = run_dir / f"round_{trace.round_id}"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "candidate.ql").write_text(trace.query_text, encoding="utf-8")
        payload = {
            "round_id": trace.round_id,
            "plan": {
                "preferred_graph_families": trace.plan.preferred_graph_families,
                "family_rationale": trace.plan.family_rationale,
                "repair_focus": trace.plan.repair_focus,
                "notes": trace.plan.notes,
                "subgoals": [
                    {
                        "goal": subgoal.goal,
                        "success_criteria": subgoal.success_criteria,
                        "retrieval_hints": subgoal.retrieval_hints,
                        "source_preferences": subgoal.source_preferences,
                    }
                    for subgoal in trace.plan.subgoals
                ],
            },
            "retrieval_summary": trace.retrieval_summary,
            "validation": {
                "compile_success": trace.validation_report.compile_success,
                "compile_fix_rounds": trace.validation_report.compile_fix_rounds,
                "compile_repair_trace": trace.validation_report.compile_repair_trace,
                "query_path": trace.validation_report.query_path,
                "test_metrics": trace.validation_report.test_metrics,
                "failed_cases": trace.validation_report.failed_cases,
                "diagnosis_labels": trace.validation_report.diagnosis_labels,
                "case_result_counts": trace.validation_report.case_result_counts,
                "analysis_errors": trace.validation_report.analysis_errors,
                "used_compile_salvage": trace.validation_report.used_compile_salvage,
                "compile_errors": trace.validation_report.compile_errors,
                "compile_error_history": trace.validation_report.compile_error_history,
            },
            "tool_traces": trace.tool_traces,
        }
        (round_dir / "trace.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_final_artifacts(
        self,
        run_dir: Path,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
        result: dict[str, object],
    ) -> None:
        (run_dir / "final_query.ql").write_text(str(result.get("final_query", "")), encoding="utf-8")
        summary = {
            "rule": {
                "rule_id": rule.rule_id,
                "title": rule.title,
                "description": rule.description,
                "language": rule.language,
                "tags": rule.tags,
            },
            "test_suite": {
                "language": test_suite.language,
                "positive_cases": len(test_suite.positive_cases),
                "negative_cases": len(test_suite.negative_cases),
                "total_cases": len(test_suite.test_cases),
            },
            "result": result,
        }
        (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip()).strip("_") or "run"


def build_test_suite_from_paths(language: str, positive_paths: list[str], negative_paths: list[str]) -> TestSuiteSpec:
    test_cases: list[TestCase] = []
    for index, path in enumerate(positive_paths, start=1):
        test_cases.append(TestCase(case_id=f"pos_{index}", source_path=path, label="positive"))
    for index, path in enumerate(negative_paths, start=1):
        test_cases.append(TestCase(case_id=f"neg_{index}", source_path=path, label="negative"))
    return TestSuiteSpec(language=language, test_cases=test_cases)
