from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from .models import (
    ApiSymbolRecord,
    DocChunkRecord,
    ExampleQueryRecord,
    KnowledgeBasePaths,
    MetaOperationRecord,
    QueryStage,
)


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha1("::".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _extract_return_type(signature: str) -> str:
    signature = signature.strip()
    if not signature:
        return ""
    if "::" in signature:
        leading = signature.split("::", 1)[0].strip()
        if " " in leading:
            return leading.split(" ", 1)[0].strip()
        return ""
    if "(" in signature:
        leading = signature.split("(", 1)[0].strip()
        if " " in leading:
            return leading.rsplit(" ", 1)[0].strip()
    return ""


def _extract_imports(query_text: str) -> list[str]:
    return re.findall(r"^\s*import\s+([A-Za-z0-9_.]+)\s*$", query_text, flags=re.MULTILINE)


def _extract_defined_predicates(query_text: str) -> list[str]:
    matches = re.findall(r"\bpredicate\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", query_text)
    return sorted(set(matches))


def _extract_metadata(query_text: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for key, value in re.findall(r"@([A-Za-z0-9_.-]+)\s+([^\n]+)", query_text):
        metadata[key] = value.strip()
    return metadata


def _guess_query_kind(query_text: str) -> str:
    metadata = _extract_metadata(query_text)
    return metadata.get("kind", "problem")


def _extract_tags(query_text: str) -> list[str]:
    tags = []
    metadata = _extract_metadata(query_text)
    raw = metadata.get("tags", "")
    if raw:
        tags.extend([part.strip() for part in raw.split() if part.strip()])
    return tags


def _extract_used_symbols(text: str) -> list[str]:
    tokens = re.findall(r"\b[A-Z][A-Za-z0-9_]*\b|\b[a-z][A-Za-z0-9_]*\s*\(", text)
    cleaned = []
    for token in tokens:
        token = token.strip()
        if token.endswith("("):
            token = token[:-1].strip()
        if len(token) > 1:
            cleaned.append(token)
    return sorted(set(cleaned))


def _guess_operation_type(meta_op: str, meta_impl: str) -> str:
    text = f"{meta_op} {meta_impl}".lower()
    if "select" in meta_impl.lower():
        return "selection"
    if "count(" in meta_impl or "sum(" in meta_impl or "avg(" in meta_impl:
        return "aggregation"
    if "predicate" in meta_impl.lower():
        return "predicate_definition"
    if "from " in meta_impl.lower():
        return "query_body"
    if "where" in text:
        return "constraint"
    return "operation"


def _guess_query_stage(meta_impl: str) -> QueryStage:
    stripped = meta_impl.lstrip()
    lowered = stripped.lower()
    if lowered.startswith("select"):
        return QueryStage.SELECT
    if lowered.startswith("from"):
        return QueryStage.FROM
    if lowered.startswith("predicate "):
        return QueryStage.HELPER_PREDICATE
    if " and" in lowered or " or" in lowered or "=" in lowered:
        return QueryStage.WHERE
    return QueryStage.UNKNOWN


class KnowledgeBaseBuilder:
    """Build normalized CodeQL knowledge-base artifacts from collected assets."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root)
        self.collect_root = self.project_root / "codeql_collect"
        self.output_root = self.project_root / "knowledge_base"

    def build(self, language: str = "cpp") -> KnowledgeBasePaths:
        paths = self._ensure_layout(language)
        api_symbols = self._build_api_symbol_records(language)
        meta_operations = self._build_meta_operation_records(language)
        examples = self._build_example_query_records(language)
        docs = self._build_doc_records(language)
        self._write_jsonl(paths.api_symbols_path, api_symbols)
        self._write_jsonl(paths.meta_operations_path, meta_operations)
        self._write_jsonl(paths.example_queries_path, examples)
        self._write_jsonl(paths.docs_path, docs)
        self._write_symbol_graph(language, api_symbols, meta_operations, examples, docs)
        return paths

    def _ensure_layout(self, language: str) -> KnowledgeBasePaths:
        raw_dir = self.output_root / "raw" / language
        normalized_dir = self.output_root / "normalized" / language
        index_dir = self.output_root / "index" / language
        for path in (raw_dir, normalized_dir, index_dir):
            path.mkdir(parents=True, exist_ok=True)
        return KnowledgeBasePaths(
            root=self.output_root,
            api_symbols_path=normalized_dir / "api_symbols.jsonl",
            meta_operations_path=normalized_dir / "meta_operations.jsonl",
            example_queries_path=normalized_dir / "example_queries.jsonl",
            docs_path=normalized_dir / "docs.jsonl",
        )

    def _build_api_symbol_records(self, language: str) -> list[ApiSymbolRecord]:
        source_path = self.collect_root / "codeql_api_collect" / f"{language}_api.json"
        if not source_path.exists():
            return []
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        records: list[ApiSymbolRecord] = []
        for item in payload.get("predicate", []):
            signature = item.get("signature", "")
            records.append(
                ApiSymbolRecord(
                    symbol_id=_stable_id("sym", language, "predicate", item.get("name", ""), signature),
                    language=language,
                    kind="predicate",
                    name=item.get("name", ""),
                    qualified_name=item.get("name", ""),
                    signature=signature,
                    args=item.get("args", []),
                    return_type=_extract_return_type(signature),
                    comments=item.get("comments", ""),
                    body=item.get("body", ""),
                    source_file="",
                    pack=language,
                    aliases=[],
                    related_symbols=_extract_used_symbols(item.get("body", "")),
                )
            )
        for item in payload.get("class", []):
            class_name = item.get("name", "")
            records.append(
                ApiSymbolRecord(
                    symbol_id=_stable_id("sym", language, "class", class_name),
                    language=language,
                    kind="class",
                    name=class_name,
                    qualified_name=class_name,
                    signature=item.get("signature", class_name),
                    args=[],
                    return_type="",
                    comments=item.get("comments", ""),
                    body="",
                    source_file="",
                    pack=language,
                    aliases=[],
                    related_symbols=list(item.get("extends", [])),
                )
            )
            for predicate in item.get("predicates", []):
                signature = predicate.get("signature", "")
                pred_name = predicate.get("name", "")
                records.append(
                    ApiSymbolRecord(
                        symbol_id=_stable_id("sym", language, "member_predicate", class_name, pred_name, signature),
                        language=language,
                        kind="member_predicate",
                        name=pred_name,
                        qualified_name=f"{class_name}::{pred_name}",
                        signature=signature,
                        args=predicate.get("args", []),
                        return_type=_extract_return_type(signature),
                        comments=predicate.get("comments", ""),
                        body=predicate.get("body", ""),
                        source_file="",
                        pack=language,
                        aliases=[pred_name],
                        related_symbols=_extract_used_symbols(predicate.get("body", "")),
                    )
                )
        return records

    def _build_meta_operation_records(self, language: str) -> list[MetaOperationRecord]:
        source_path = self.collect_root / "codeql_query_op" / "codeql_query_op.json"
        if not source_path.exists():
            return []
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        records: list[MetaOperationRecord] = []
        for item in payload:
            meta_op = item.get("meta_op", "")
            meta_impl = item.get("meta_impl", "")
            records.append(
                MetaOperationRecord(
                    op_id=_stable_id("op", language, meta_op, item.get("reference_path", "")),
                    language=language,
                    meta_op=meta_op,
                    meta_impl=meta_impl,
                    reference_path=item.get("reference_path", ""),
                    operation_type=_guess_operation_type(meta_op, meta_impl),
                    used_symbols=_extract_used_symbols(meta_impl),
                    query_stage=_guess_query_stage(meta_impl),
                    applicable_scenarios=self._infer_scenarios(meta_op, meta_impl),
                )
            )
        return records

    def _build_example_query_records(self, language: str) -> list[ExampleQueryRecord]:
        source_path = self.collect_root / "codeql_query_op" / f"codeql_code_{language}.json"
        if not source_path.exists():
            return []
        payload = json.loads(source_path.read_text(encoding="utf-8"))
        records: list[ExampleQueryRecord] = []
        for reference_path, query_text in payload.items():
            records.append(
                ExampleQueryRecord(
                    example_id=_stable_id("ex", language, reference_path),
                    language=language,
                    reference_path=reference_path,
                    query_text=query_text,
                    metadata=_extract_metadata(query_text),
                    imports=_extract_imports(query_text),
                    defined_predicates=_extract_defined_predicates(query_text),
                    used_symbols=_extract_used_symbols(query_text),
                    query_kind=_guess_query_kind(query_text),
                    tags=_extract_tags(query_text),
                )
            )
        return records

    def _build_doc_records(self, language: str) -> list[DocChunkRecord]:
        docs_dir = self.collect_root / "codeql_language_guide" / language
        if not docs_dir.exists():
            return []
        records: list[DocChunkRecord] = []
        for path in sorted(p for p in docs_dir.rglob("*") if p.is_file()):
            text = path.read_text(encoding="utf-8", errors="ignore")
            chunks = self._chunk_text(text)
            title = path.stem
            for index, chunk in enumerate(chunks):
                records.append(
                    DocChunkRecord(
                        doc_id=_stable_id("doc", language, str(path.relative_to(docs_dir)), str(index)),
                        language=language,
                        title=title,
                        section=f"{title}#{index}",
                        chunk_text=chunk,
                        doc_type="library-doc",
                        mentioned_symbols=_extract_used_symbols(chunk),
                        mentioned_imports=re.findall(r"`import\s+([A-Za-z0-9_.]+)`", chunk),
                        source_url_or_path=str(path),
                    )
                )
        return records

    def _infer_scenarios(self, meta_op: str, meta_impl: str) -> list[str]:
        text = f"{meta_op} {meta_impl}".lower()
        scenarios = []
        if "data flow" in text or "source" in text or "sink" in text:
            scenarios.append("data_flow")
        if "function" in text:
            scenarios.append("function_analysis")
        if "class" in text:
            scenarios.append("type_analysis")
        if "file" in text or "namespace" in text:
            scenarios.append("architecture")
        return scenarios

    def _chunk_text(self, text: str, max_chars: int = 1200) -> list[str]:
        clean = text.strip()
        if not clean:
            return []
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", clean) if part.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = paragraph
        if current:
            chunks.append(current)
        return chunks

    def _write_jsonl(self, path: Path, records: list[object]) -> None:
        lines = [json.dumps(asdict(record), ensure_ascii=False) for record in records]
        path.write_text("\n".join(lines), encoding="utf-8")

    def _write_symbol_graph(
        self,
        language: str,
        symbols: list[ApiSymbolRecord],
        meta_operations: list[MetaOperationRecord],
        examples: list[ExampleQueryRecord],
        docs: list[DocChunkRecord],
    ) -> None:
        graph_path = self.output_root / "index" / language / "symbol_graph.json"
        edges: list[dict[str, str]] = []
        symbol_names = {record.name for record in symbols}
        for record in symbols:
            for related in record.related_symbols:
                if related in symbol_names:
                    edges.append({"src": record.name, "dst": related, "type": "symbol_to_symbol"})
        for record in meta_operations:
            for symbol in record.used_symbols:
                if symbol in symbol_names:
                    edges.append({"src": record.op_id, "dst": symbol, "type": "meta_operation_to_symbol"})
        for record in examples:
            for symbol in record.used_symbols:
                if symbol in symbol_names:
                    edges.append({"src": record.example_id, "dst": symbol, "type": "example_to_symbol"})
        for record in docs:
            for symbol in record.mentioned_symbols:
                if symbol in symbol_names:
                    edges.append({"src": record.doc_id, "dst": symbol, "type": "doc_to_symbol"})
        graph_path.write_text(json.dumps(edges, ensure_ascii=False, indent=2), encoding="utf-8")
