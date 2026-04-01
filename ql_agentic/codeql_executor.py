from __future__ import annotations

import csv
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .models import RuleSpec, RunConfig, TestCase, TestSuiteSpec
from .progress import ProgressReporter


CPP_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".c++"}


@dataclass(slots=True)
class CompileResult:
    success: bool
    command: list[str]
    query_path: str
    stdout: str
    stderr: str
    returncode: int


@dataclass(slots=True)
class CaseAnalysisResult:
    case_id: str
    database_path: str
    output_path: str
    alert_count: int
    stdout: str
    stderr: str
    returncode: int


@dataclass(slots=True)
class TestEvaluationResult:
    metrics: dict[str, int]
    failed_cases: list[str]
    case_result_counts: dict[str, int]
    analysis_errors: list[str]


class CodeQLExecutor:
    """Thin wrapper around the CodeQL CLI for compile, database creation, and analysis."""

    def __init__(
        self,
        project_root: str | Path,
        config: RunConfig,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self.project_root = Path(project_root)
        self.config = config
        self.codeql_binary = config.codeql_binary or "codeql"
        self.reporter = reporter

    def query_pack_root(self, language: str) -> Path:
        if self.config.query_pack_root:
            return Path(self.config.query_pack_root)
        if language == "cpp":
            return self.project_root / "codeql" / "cpp" / "ql" / "src"
        raise ValueError(f"Unsupported language for query pack root: {language}")

    def search_path(self) -> str:
        if self.config.codeql_search_path:
            return self.config.codeql_search_path
        return str(self.project_root / "codeql")

    def output_dir(self, language: str, rule: RuleSpec) -> Path:
        safe_rule_id = _slug(rule.rule_id or rule.title)
        path = self.query_pack_root(language) / self.config.query_output_subdir / safe_rule_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def materialize_query(self, rule: RuleSpec, round_id: int, query_text: str, attempt: int = 0) -> Path:
        output_dir = self.output_dir(rule.language, rule)
        query_path = output_dir / f"round_{round_id}_attempt_{attempt}.ql"
        query_path.write_text(query_text, encoding="utf-8")
        return query_path

    def compile_query(self, query_path: str | Path) -> CompileResult:
        command = [
            self.codeql_binary,
            "query",
            "compile",
            str(query_path),
            f"--search-path={self.search_path()}",
        ]
        self._log("COMPILING", "compile_query", "Compiling candidate query.", query_path=query_path)
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        log_fields: dict[str, object] = {
            "query_path": query_path,
            "returncode": proc.returncode,
        }
        if proc.returncode != 0:
            error_text = _compact_output(proc.stderr.strip() or proc.stdout.strip())
            if error_text:
                log_fields["stderr"] = error_text
        self._log(
            "COMPILE_OK" if proc.returncode == 0 else "COMPILE_FAILED",
            "compile_query",
            "Query compilation finished.",
            **log_fields,
        )
        return CompileResult(
            success=proc.returncode == 0,
            command=command,
            query_path=str(query_path),
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
        )

    def evaluate_query(
        self,
        query_path: str | Path,
        rule: RuleSpec,
        test_suite: TestSuiteSpec,
    ) -> TestEvaluationResult:
        self._log(
            "ANALYZING",
            "evaluate_query",
            "Evaluating query on test suite.",
            query_path=query_path,
            total_cases=len(test_suite.test_cases),
            positive_cases=len(test_suite.positive_cases),
            negative_cases=len(test_suite.negative_cases),
        )
        tp = fp = tn = fn = 0
        failed_cases: list[str] = []
        case_result_counts: dict[str, int] = {}
        analysis_errors: list[str] = []
        total_cases = len(test_suite.test_cases)
        for index, case in enumerate(test_suite.test_cases, start=1):
            self._log(
                "ANALYZING",
                "case_start",
                "Running query on test case.",
                case_id=case.case_id,
                label=case.label,
                case_index=f"{index}/{total_cases}",
            )
            db_path = self.ensure_database(case, rule.language)
            if not db_path:
                failed_cases.append(case.case_id)
                analysis_errors.append(f"{case.case_id}: database creation failed.")
                self._log(
                    "DB_FAILED",
                    "case_database",
                    "Database was unavailable for test case.",
                    case_id=case.case_id,
                )
                if case.label == "positive":
                    fn += 1
                else:
                    fp += 1
                continue
            analysis = self.analyze_query(query_path, db_path, case.case_id)
            case_result_counts[case.case_id] = analysis.alert_count
            if analysis.returncode != 0:
                failed_cases.append(case.case_id)
                analysis_errors.append(f"{case.case_id}: {analysis.stderr.strip()}")
                self._log(
                    "ANALYSIS_FAILED",
                    "case_finish",
                    "Query analysis failed for test case.",
                    case_id=case.case_id,
                    returncode=analysis.returncode,
                )
                if case.label == "positive":
                    fn += 1
                else:
                    fp += 1
                continue
            predicted_positive = analysis.alert_count > 0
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
            self._log(
                "CASE_DONE",
                "case_finish",
                "Finished test case.",
                case_id=case.case_id,
                alerts=analysis.alert_count,
                predicted_positive=predicted_positive,
                metrics=f"tp={tp},fp={fp},tn={tn},fn={fn}",
            )
        self._log(
            "ANALYSIS_DONE",
            "evaluate_query",
            "Completed evaluation on test suite.",
            metrics=f"tp={tp},fp={fp},tn={tn},fn={fn}",
            failed_cases=len(failed_cases),
        )
        return TestEvaluationResult(
            metrics={"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            failed_cases=failed_cases,
            case_result_counts=case_result_counts,
            analysis_errors=analysis_errors,
        )

    def analyze_query(self, query_path: str | Path, database_path: str | Path, case_id: str) -> CaseAnalysisResult:
        output_path = self._analysis_output_path(query_path, case_id)
        command = [
            self.codeql_binary,
            "database",
            "analyze",
            str(database_path),
            "--format=csv",
            f"--output={output_path}",
            str(query_path),
            f"--search-path={self.search_path()}",
            "--rerun",
        ]
        self._log(
            "ANALYZING",
            "database_analyze",
            "Analyzing CodeQL database for case.",
            case_id=case_id,
            database_path=database_path,
        )
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        alert_count = self._count_csv_rows(output_path) if proc.returncode == 0 else 0
        self._log(
            "ANALYSIS_OK" if proc.returncode == 0 else "ANALYSIS_FAILED",
            "database_analyze",
            "Finished CodeQL database analysis.",
            case_id=case_id,
            returncode=proc.returncode,
            alerts=alert_count,
        )
        return CaseAnalysisResult(
            case_id=case_id,
            database_path=str(database_path),
            output_path=str(output_path),
            alert_count=alert_count,
            stdout=proc.stdout,
            stderr=proc.stderr,
            returncode=proc.returncode,
        )

    def ensure_database(self, case: TestCase, language: str) -> str | None:
        if case.db_path and Path(case.db_path).exists():
            self._log("DB_READY", "ensure_database", "Using provided test database.", case_id=case.case_id, db_path=case.db_path)
            return case.db_path
        db_path = self.case_path_to_database_path(case.source_path)
        if db_path and Path(db_path).exists() and self.config.reuse_existing_databases:
            self._log("DB_READY", "ensure_database", "Reusing existing database.", case_id=case.case_id, db_path=db_path)
            return db_path
        if not self.config.auto_create_databases:
            return db_path if db_path and Path(db_path).exists() else None
        return self.create_database(case.source_path, language)

    def create_database(self, case_path: str | Path, language: str) -> str | None:
        case_path = str(case_path)
        if language != "cpp":
            raise ValueError(f"Unsupported language for database creation: {language}")
        database_path = self.case_path_to_database_path(case_path)
        case_dir = str(Path(case_path).parent)
        compiler = self._compiler_for_case(case_path)
        object_path = str(Path(case_path).with_suffix(".o"))
        build_command = f"{compiler} -c {case_path} -o {object_path}"
        command = [
            self.codeql_binary,
            "database",
            "create",
            database_path,
            f"--language={language}",
            f"--command={build_command}",
            f"--source-root={case_dir}",
        ]
        self._log(
            "DB_CREATING",
            "create_database",
            "Creating CodeQL database for case.",
            case_path=case_path,
            database_path=database_path,
        )
        proc = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self._log(
            "DB_READY" if proc.returncode == 0 and Path(database_path).exists() else "DB_FAILED",
            "create_database",
            "Finished database creation.",
            case_path=case_path,
            database_path=database_path,
            returncode=proc.returncode,
        )
        if proc.returncode == 0 and Path(database_path).exists():
            return database_path
        return None

    def case_path_to_database_path(self, case_path: str | Path) -> str:
        path = Path(case_path)
        return str(path.parent / f"{path.stem}_db")

    def database_path_to_case_path(self, database_path: str | Path) -> str | None:
        path = Path(database_path)
        stem = path.name.removesuffix("_db")
        for extension in (".c", ".cc", ".cpp", ".cxx"):
            candidate = path.parent / f"{stem}{extension}"
            if candidate.exists():
                return str(candidate)
        return None

    def _analysis_output_path(self, query_path: str | Path, case_id: str) -> Path:
        query_dir = Path(query_path).parent
        results_dir = query_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        return results_dir / f"{case_id}.csv"

    def _count_csv_rows(self, output_path: str | Path) -> int:
        path = Path(output_path)
        if not path.exists():
            return 0
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.reader(handle)
            return sum(1 for row in reader if row)

    def _compiler_for_case(self, case_path: str | Path) -> str:
        suffix = Path(case_path).suffix.lower()
        if suffix == ".c":
            return "gcc"
        return "g++"

    def _log(self, status: str, step: str, message: str, **fields: object) -> None:
        if self.reporter is not None:
            self.reporter.log(status, step, message, **fields)


def codeql_available(binary: str = "codeql") -> bool:
    return shutil.which(binary) is not None


def _slug(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return safe.strip("_") or "rule"


def _compact_output(text: str, limit: int = 1600) -> str:
    return re.sub(r"\s+", " ", text).strip()[:limit]
