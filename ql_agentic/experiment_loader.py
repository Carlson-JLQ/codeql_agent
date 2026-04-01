from __future__ import annotations

import json
import re
from pathlib import Path

from .models import RuleSpec, TestCase, TestSuiteSpec


def load_experiment_rule(
    json_path: str | Path,
    main_title: str | None = None,
    category: str | None = None,
) -> tuple[RuleSpec, TestSuiteSpec]:
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    for group_name, rules in payload.get("data", {}).items():
        if category and group_name != category:
            continue
        for rule in rules:
            if main_title and rule.get("main_title") != main_title:
                continue
            return _build_rule_and_suite(rule)
    raise ValueError(f"No matching rule found in {json_path}.")


def load_all_experiment_rules(json_path: str | Path) -> list[tuple[RuleSpec, TestSuiteSpec]]:
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pairs: list[tuple[RuleSpec, TestSuiteSpec]] = []
    for _, rules in payload.get("data", {}).items():
        for rule in rules:
            pairs.append(_build_rule_and_suite(rule))
    return pairs


def _build_rule_and_suite(rule: dict[str, object]) -> tuple[RuleSpec, TestSuiteSpec]:
    language = "cpp"
    rule_spec = RuleSpec(
        rule_id=str(rule.get("main_title", rule.get("title", "rule"))),
        title=str(rule.get("title", rule.get("main_title", "rule"))),
        description=str(rule.get("description", "")),
        language=language,
        tags=[str(rule.get("category", ""))] if rule.get("category") else [],
    )
    suite = build_test_suite_from_rule_entry(rule, language)
    return rule_spec, suite


def build_test_suite_from_rule_entry(rule: dict[str, object], language: str = "cpp") -> TestSuiteSpec:
    rule_test_path = Path(str(rule.get("rule_test_path", "")))
    case_paths = sorted(
        [path for path in rule_test_path.iterdir() if path.is_file() and path.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"}],
        key=_case_sort_key,
    )
    labeled_cases = []
    for path in case_paths:
        label = infer_case_label(path)
        labeled_cases.append(
            TestCase(
                case_id=path.stem,
                source_path=str(path),
                db_path=str(path.with_name(f"{path.stem}_db")) if path.with_name(f"{path.stem}_db").exists() else "",
                label=label,
                case_summary=extract_case_summary(path),
            )
        )
    if labeled_cases and not any(case.label == "positive" for case in labeled_cases):
        positive_count = int(rule.get("positive_case_amount", 0))
        labeled_cases = _fallback_assign_labels(labeled_cases, positive_count)
    return TestSuiteSpec(language=language, test_cases=labeled_cases)


def subset_test_suite(
    test_suite: TestSuiteSpec,
    max_positive_cases: int = 0,
    max_negative_cases: int = 0,
) -> TestSuiteSpec:
    positives = test_suite.positive_cases
    negatives = test_suite.negative_cases
    if max_positive_cases > 0:
        positives = positives[:max_positive_cases]
    if max_negative_cases > 0:
        negatives = negatives[:max_negative_cases]
    selected = positives + negatives
    selected.sort(key=lambda case: _case_sort_key(Path(case.source_path)))
    return TestSuiteSpec(language=test_suite.language, test_cases=selected)


def infer_case_label(case_path: str | Path) -> str:
    text = Path(case_path).read_text(encoding="utf-8", errors="ignore")
    if "CHECK-MESSAGES" in text:
        return "positive"
    if "CHECK-NOTES" in text:
        return "positive"
    return "negative"


def extract_case_summary(case_path: str | Path, max_lines: int = 3) -> str:
    lines = Path(case_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    compact = [line.strip() for line in lines if line.strip()]
    return " ".join(compact[:max_lines])[:280]


def _fallback_assign_labels(cases: list[TestCase], positive_count: int) -> list[TestCase]:
    updated: list[TestCase] = []
    for index, case in enumerate(cases):
        label = "positive" if index < positive_count else "negative"
        updated.append(
            TestCase(
                case_id=case.case_id,
                source_path=case.source_path,
                db_path=case.db_path,
                label=label,
                case_summary=case.case_summary,
            )
        )
    return updated


def _case_sort_key(path: Path) -> tuple[int, str]:
    match = re.search(r"_case_(\d+)$", path.stem)
    if match:
        return int(match.group(1)), path.name
    return 10**9, path.name
