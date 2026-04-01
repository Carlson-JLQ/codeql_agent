from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiment_loader import load_experiment_rule
from .models import RuleSpec, RunConfig, TestCase, TestSuiteSpec
from .orchestrator import ClosedLoopOrchestrator


def load_run_spec(path: str | Path, rule_main_title: str | None = None) -> tuple[RuleSpec, TestSuiteSpec, RunConfig]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "data" in payload:
        rule, test_suite = load_experiment_rule(path, main_title=rule_main_title)
        return rule, test_suite, RunConfig()
    rule_data = payload["rule"]
    tests_data = payload["tests"]
    config_data = payload.get("config", {})
    rule = RuleSpec(
        rule_id=rule_data["rule_id"],
        title=rule_data["title"],
        description=rule_data["description"],
        language=rule_data["language"],
        tags=rule_data.get("tags", []),
    )
    test_cases = [
        TestCase(
            case_id=item["case_id"],
            source_path=item["source_path"],
            db_path=item.get("db_path", ""),
            label=item["label"],
            case_summary=item.get("case_summary", ""),
        )
        for item in tests_data["test_cases"]
    ]
    test_suite = TestSuiteSpec(language=tests_data["language"], test_cases=test_cases)
    config = RunConfig(**config_data)
    return rule, test_suite, config


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop CodeQL query synthesis prototype.")
    parser.add_argument("spec", help="Path to a JSON run spec.")
    parser.add_argument("--project-root", default=".", help="Project root containing codeql_collect.")
    parser.add_argument("--rule-main-title", default=None, help="Rule main_title when using experiment JSON input.")
    args = parser.parse_args()
    rule, test_suite, config = load_run_spec(args.spec, rule_main_title=args.rule_main_title)
    orchestrator = ClosedLoopOrchestrator(args.project_root)
    result = orchestrator.run(rule, test_suite, config)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
