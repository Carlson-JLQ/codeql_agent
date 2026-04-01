from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import random

from .experiment_loader import load_all_experiment_rules, load_experiment_rule, subset_test_suite
from .models import RunConfig
from .orchestrator import ClosedLoopOrchestrator


def run_single_rule(
    project_root: str | Path,
    spec_path: str | Path,
    rule_main_title: str,
    config: RunConfig,
) -> dict[str, object]:
    rule, test_suite = load_experiment_rule(spec_path, main_title=rule_main_title)
    test_suite = subset_test_suite(
        test_suite,
        max_positive_cases=config.max_positive_cases,
        max_negative_cases=config.max_negative_cases,
    )
    orchestrator = ClosedLoopOrchestrator(project_root)
    return orchestrator.run(rule, test_suite, config)


def run_all_rules(
    project_root: str | Path,
    spec_path: str | Path,
    config: RunConfig,
) -> list[dict[str, object]]:
    return run_rule_batch(project_root, spec_path, config)


def run_rule_batch(
    project_root: str | Path,
    spec_path: str | Path,
    config: RunConfig,
    rule_main_titles: list[str] | None = None,
    random_sample_size: int = 0,
    random_seed: int = 0,
) -> list[dict[str, object]]:
    orchestrator = ClosedLoopOrchestrator(project_root)
    results: list[dict[str, object]] = []
    all_pairs = load_all_experiment_rules(spec_path)
    if rule_main_titles:
        wanted = set(rule_main_titles)
        all_pairs = [pair for pair in all_pairs if pair[0].rule_id in wanted]
    elif random_sample_size > 0:
        rng = random.Random(random_seed)
        sample_size = min(random_sample_size, len(all_pairs))
        all_pairs = rng.sample(all_pairs, sample_size)
    for rule, test_suite in all_pairs:
        scoped_suite = subset_test_suite(
            test_suite,
            max_positive_cases=config.max_positive_cases,
            max_negative_cases=config.max_negative_cases,
        )
        per_rule_config = replace(config)
        run_prefix = config.run_name.strip()
        per_rule_config.run_name = f"{run_prefix}_{rule.rule_id}" if run_prefix else rule.rule_id
        results.append(
            {
                "rule_id": rule.rule_id,
                "result": orchestrator.run(rule, scoped_suite, per_rule_config),
            }
        )
    return results


def summarize_batch_results(results: list[dict[str, object]]) -> dict[str, object]:
    status_counts: Counter[str] = Counter()
    preferred_family_counts: Counter[str] = Counter()
    graph_intent_counts: Counter[str] = Counter()
    compiler_counts: Counter[str] = Counter()
    compile_success_count = 0
    used_compile_salvage_count = 0
    metric_totals = Counter({"tp": 0, "fp": 0, "tn": 0, "fn": 0})
    sampled_rules: list[str] = []

    for item in results:
        rule_id = str(item.get("rule_id", ""))
        sampled_rules.append(rule_id)
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        status_counts[str(result.get("status", "unknown"))] += 1
        if result.get("used_compile_salvage"):
            used_compile_salvage_count += 1
        traces = result.get("traces", [])
        if isinstance(traces, list) and traces:
            final_trace = traces[-1]
            if isinstance(final_trace, dict):
                plan = final_trace.get("plan", {})
                if isinstance(plan, dict):
                    for family in plan.get("preferred_graph_families", []):
                        preferred_family_counts[str(family)] += 1
                validation = final_trace.get("validation", {})
                if isinstance(validation, dict):
                    if validation.get("compile_success"):
                        compile_success_count += 1
                    metrics = validation.get("test_metrics", {})
                    if isinstance(metrics, dict):
                        for metric in ("tp", "fp", "tn", "fn"):
                            metric_totals[metric] += int(metrics.get(metric, 0) or 0)
                for tool_trace in final_trace.get("tool_traces", []):
                    if not isinstance(tool_trace, str):
                        continue
                    if tool_trace.startswith("query_plan_graph_intent: "):
                        graph_intent_counts[tool_trace.split(": ", 1)[1].strip()] += 1
                    elif tool_trace.startswith("query_plan_graph_compiler: "):
                        compiler_counts[tool_trace.split(": ", 1)[1].strip()] += 1

    total_rules = len(results)
    fully_correct_rules = 0
    for item in results:
        result = item.get("result", {})
        if not isinstance(result, dict):
            continue
        traces = result.get("traces", [])
        if not isinstance(traces, list) or not traces:
            continue
        validation = traces[-1].get("validation", {})
        if not isinstance(validation, dict):
            continue
        metrics = validation.get("test_metrics", {})
        if isinstance(metrics, dict) and int(metrics.get("fp", 0) or 0) == 0 and int(metrics.get("fn", 0) or 0) == 0:
            fully_correct_rules += 1

    return {
        "sampled_rules": sampled_rules,
        "total_rules": total_rules,
        "status_counts": dict(status_counts),
        "preferred_graph_families": dict(preferred_family_counts),
        "graph_intents": dict(graph_intent_counts),
        "graph_compilers": dict(compiler_counts),
        "compile_success_rules": compile_success_count,
        "fully_correct_rules": fully_correct_rules,
        "used_compile_salvage_rules": used_compile_salvage_count,
        "aggregate_metrics": dict(metric_totals),
    }


def build_config_from_args(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        max_rounds=args.max_rounds,
        max_compile_fix_rounds=args.max_compile_fix_rounds,
        max_stagnation_rounds=args.max_stagnation_rounds,
        top_k=args.top_k,
        output_root=args.output_root,
        run_name=args.run_name or "",
        save_artifacts=not args.no_save_artifacts,
        max_positive_cases=args.max_positive_cases,
        max_negative_cases=args.max_negative_cases,
        enable_progress_logs=not args.disable_progress_logs,
        enable_python_tools=not args.disable_python_tools,
        enable_llm=not args.disable_llm,
        llm_temperature=args.llm_temperature,
        llm_timeout_seconds=args.llm_timeout_seconds,
        llm_max_tool_rounds=args.llm_max_tool_rounds,
        enable_agentic_retrieval=not args.disable_agentic_retrieval,
        allow_heuristic_fallback=not args.disable_heuristic_fallback,
        enable_compile_salvage=args.enable_compile_salvage,
        use_real_codeql=not args.disable_real_codeql,
        codeql_binary=args.codeql_binary,
        codeql_search_path=args.codeql_search_path or "",
        query_pack_root=args.query_pack_root or "",
        query_output_subdir=args.query_output_subdir,
        reuse_existing_databases=not args.no_reuse_existing_databases,
        auto_create_databases=not args.no_auto_create_databases,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ql_agentic workflow on real experiment rules.")
    parser.add_argument("spec", help="Path to an experiment JSON spec.")
    parser.add_argument("--project-root", default=".", help="Project root.")
    parser.add_argument("--rule-main-title", default="", help="Single rule main_title to run.")
    parser.add_argument("--run-all", action="store_true", help="Run all rules in the experiment spec.")
    parser.add_argument("--random-sample-size", type=int, default=0, help="Randomly sample this many rules from the experiment spec.")
    parser.add_argument("--random-seed", type=int, default=0, help="Random seed used with --random-sample-size.")
    parser.add_argument("--output-root", default="runs", help="Directory for run artifacts.")
    parser.add_argument("--run-name", default="", help="Override run directory name for single-rule runs.")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-compile-fix-rounds", type=int, default=2)
    parser.add_argument("--max-stagnation-rounds", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-positive-cases", type=int, default=0)
    parser.add_argument("--max-negative-cases", type=int, default=0)
    parser.add_argument("--disable-progress-logs", action="store_true")
    parser.add_argument("--disable-python-tools", action="store_true")
    parser.add_argument("--disable-llm", action="store_true")
    parser.add_argument("--disable-agentic-retrieval", action="store_true")
    parser.add_argument("--disable-heuristic-fallback", action="store_true")
    parser.add_argument("--enable-compile-salvage", action="store_true", help="Enable conservative compile-salvage fallback for debugging.")
    parser.add_argument("--llm-temperature", type=float, default=0.2)
    parser.add_argument("--llm-timeout-seconds", type=int, default=120)
    parser.add_argument("--llm-max-tool-rounds", type=int, default=1)
    parser.add_argument("--disable-real-codeql", action="store_true")
    parser.add_argument("--codeql-binary", default="codeql")
    parser.add_argument("--codeql-search-path", default="")
    parser.add_argument("--query-pack-root", default="")
    parser.add_argument("--query-output-subdir", default="ql_agentic_runs")
    parser.add_argument("--no-reuse-existing-databases", action="store_true")
    parser.add_argument("--no-auto-create-databases", action="store_true")
    parser.add_argument("--no-save-artifacts", action="store_true")
    args = parser.parse_args()

    config = build_config_from_args(args)
    if args.run_all or args.random_sample_size > 0:
        result = run_rule_batch(
            args.project_root,
            args.spec,
            config,
            random_sample_size=args.random_sample_size,
            random_seed=args.random_seed,
        )
        payload = {
            "summary": summarize_batch_results(result),
            "results": result,
        }
    else:
        if not args.rule_main_title:
            parser.error("--rule-main-title is required unless --run-all or --random-sample-size is used.")
        payload = run_single_rule(args.project_root, args.spec, args.rule_main_title, config)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
