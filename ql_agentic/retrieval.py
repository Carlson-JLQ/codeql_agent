from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable, TypeVar

from .models import (
    ApiSymbolRecord,
    DocChunkRecord,
    ExampleQueryRecord,
    KnowledgeBasePaths,
    KnowledgeBundle,
    MetaOperationRecord,
)

T = TypeVar("T")


def _load_jsonl(path: Path, record_type: type[T]) -> list[T]:
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        records.append(record_type(**json.loads(line)))
    return records


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]+", text.lower()))


def _score(query: str, text: str) -> float:
    q_tokens = _tokenize(query)
    t_tokens = _tokenize(text)
    if not q_tokens or not t_tokens:
        return 0.0
    overlap = len(q_tokens & t_tokens)
    return overlap / math.sqrt(len(q_tokens) * len(t_tokens))


def _exact_terms(text: str) -> list[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]+", text)


def _dedupe(records: Iterable[T], key_fn) -> list[T]:
    seen: set[str] = set()
    result: list[T] = []
    for record in records:
        key = key_fn(record)
        if key in seen:
            continue
        seen.add(key)
        result.append(record)
    return result


def _rank(query: str, records: Iterable[T], text_fn, top_k: int) -> list[T]:
    scored = []
    for record in records:
        score = _score(query, text_fn(record))
        if score > 0:
            scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [record for _, record in scored[:top_k]]


class UnifiedRetriever:
    """Graph-enhanced retrieval over normalized CodeQL knowledge-base artifacts."""

    def __init__(self, paths: KnowledgeBasePaths) -> None:
        self.paths = paths
        self.language = paths.api_symbols_path.parent.name
        self.symbols = _load_jsonl(paths.api_symbols_path, ApiSymbolRecord)
        self.meta_operations = _load_jsonl(paths.meta_operations_path, MetaOperationRecord)
        self.examples = _load_jsonl(paths.example_queries_path, ExampleQueryRecord)
        self.docs = _load_jsonl(paths.docs_path, DocChunkRecord)
        self.graph_neighbors = self._load_symbol_graph(paths.root / "index")
        self.symbol_name_index: dict[str, list[ApiSymbolRecord]] = defaultdict(list)
        self.example_symbol_index: dict[str, list[ExampleQueryRecord]] = defaultdict(list)
        self.meta_symbol_index: dict[str, list[MetaOperationRecord]] = defaultdict(list)
        self.doc_symbol_index: dict[str, list[DocChunkRecord]] = defaultdict(list)
        for record in self.symbols:
            for key in {record.name.lower(), record.qualified_name.lower(), *[alias.lower() for alias in record.aliases]}:
                if key:
                    self.symbol_name_index[key].append(record)
        for record in self.examples:
            for symbol in record.used_symbols:
                self.example_symbol_index[symbol.lower()].append(record)
        for record in self.meta_operations:
            for symbol in record.used_symbols:
                self.meta_symbol_index[symbol.lower()].append(record)
        for record in self.docs:
            for symbol in record.mentioned_symbols:
                self.doc_symbol_index[symbol.lower()].append(record)

    def retrieve_symbols(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        exact_terms: list[str] | None = None,
        preferred_kinds: list[str] | None = None,
    ) -> list[ApiSymbolRecord]:
        scoped = [record for record in self.symbols if record.language == language]
        exact_matches = self._exact_symbol_matches(exact_terms or _exact_terms(query), language, preferred_kinds)
        ranked = _rank(
            query,
            [record for record in scoped if self._kind_allowed(record, preferred_kinds)],
            lambda record: " ".join([record.name, record.signature, record.comments, record.body]),
            top_k * 3,
        )
        expanded = self._expand_symbols(exact_matches, language, preferred_kinds)
        return _dedupe(exact_matches + expanded + ranked, lambda record: record.symbol_id)[:top_k]

    def retrieve_meta_operations(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        seed_symbols: list[str] | None = None,
        query_stage: str | None = None,
    ) -> list[MetaOperationRecord]:
        scoped = [record for record in self.meta_operations if record.language == language]
        linked = self._linked_meta_operations(seed_symbols or [])
        if query_stage:
            linked = [record for record in linked if _stage_value(record.query_stage) == query_stage]
            scoped = [record for record in scoped if _stage_value(record.query_stage) == query_stage]
        ranked = _rank(
            query,
            scoped,
            lambda record: " ".join([record.meta_op, record.meta_impl, " ".join(record.applicable_scenarios)]),
            top_k * 3,
        )
        return _dedupe(linked + ranked, lambda record: record.op_id)[:top_k]

    def retrieve_examples(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        seed_symbols: list[str] | None = None,
    ) -> list[ExampleQueryRecord]:
        scoped = [record for record in self.examples if record.language == language]
        linked = self._linked_examples(seed_symbols or [])
        ranked = _rank(
            query,
            scoped,
            lambda record: " ".join([record.reference_path, record.query_text, " ".join(record.tags)]),
            top_k * 3,
        )
        return _dedupe(linked + ranked, lambda record: record.example_id)[:top_k]

    def retrieve_docs(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        seed_symbols: list[str] | None = None,
    ) -> list[DocChunkRecord]:
        scoped = [record for record in self.docs if record.language == language]
        linked = self._linked_docs(seed_symbols or [])
        ranked = _rank(query, scoped, lambda record: " ".join([record.title, record.section, record.chunk_text]), top_k * 3)
        return _dedupe(linked + ranked, lambda record: record.doc_id)[:top_k]

    def retrieve_compilation_fixes(self, error_text: str, language: str, top_k: int = 5) -> KnowledgeBundle:
        error_terms = _exact_terms(error_text)
        symbols = self.retrieve_symbols(error_text, language, top_k=top_k, exact_terms=error_terms)
        seed_symbols = [record.name for record in symbols]
        return KnowledgeBundle(
            symbols=symbols,
            meta_operations=self.retrieve_meta_operations(error_text, language, top_k=top_k, seed_symbols=seed_symbols),
            examples=self.retrieve_examples(error_text, language, top_k=top_k, seed_symbols=seed_symbols),
            docs=self.retrieve_docs(error_text, language, top_k=top_k, seed_symbols=seed_symbols),
        )

    def lookup_symbol(self, symbol_query: str, language: str, top_k: int = 5) -> list[ApiSymbolRecord]:
        terms = _exact_terms(symbol_query) or [symbol_query]
        exact = self._exact_symbol_matches(terms, language)
        if exact:
            return exact[:top_k]
        scoped = [record for record in self.symbols if record.language == language]
        ranked = _rank(
            symbol_query,
            scoped,
            lambda record: " ".join([record.name, record.qualified_name, record.signature, record.comments, record.body]),
            top_k,
        )
        return ranked[:top_k]

    def lookup_examples(
        self,
        query: str,
        language: str,
        top_k: int = 3,
        seed_symbols: list[str] | None = None,
    ) -> list[ExampleQueryRecord]:
        return self.retrieve_examples(query, language, top_k=top_k, seed_symbols=seed_symbols)

    def lookup_meta_operations(
        self,
        query: str,
        language: str,
        top_k: int = 3,
        seed_symbols: list[str] | None = None,
        query_stage: str | None = None,
    ) -> list[MetaOperationRecord]:
        return self.retrieve_meta_operations(
            query,
            language,
            top_k=top_k,
            seed_symbols=seed_symbols,
            query_stage=query_stage,
        )

    def lookup_docs(
        self,
        query: str,
        language: str,
        top_k: int = 3,
        seed_symbols: list[str] | None = None,
    ) -> list[DocChunkRecord]:
        return self.retrieve_docs(query, language, top_k=top_k, seed_symbols=seed_symbols)

    def lookup_imports(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        seed_symbols: list[str] | None = None,
    ) -> list[dict[str, object]]:
        examples = self.retrieve_examples(query, language, top_k=top_k * 3, seed_symbols=seed_symbols)
        docs = self.retrieve_docs(query, language, top_k=top_k * 3, seed_symbols=seed_symbols)
        support: dict[str, dict[str, object]] = {}
        for example in examples:
            for import_name in example.imports:
                entry = support.setdefault(
                    import_name,
                    {"import": import_name, "example_paths": [], "doc_titles": [], "support": 0},
                )
                entry["support"] = int(entry["support"]) + 1
                example_paths = entry["example_paths"]
                if isinstance(example_paths, list) and example.reference_path not in example_paths:
                    example_paths.append(example.reference_path)
        for doc in docs:
            for import_name in doc.mentioned_imports:
                entry = support.setdefault(
                    import_name,
                    {"import": import_name, "example_paths": [], "doc_titles": [], "support": 0},
                )
                entry["support"] = int(entry["support"]) + 1
                doc_titles = entry["doc_titles"]
                if isinstance(doc_titles, list) and doc.title not in doc_titles:
                    doc_titles.append(doc.title)
        ranked = sorted(
            support.values(),
            key=lambda item: (-int(item["support"]), str(item["import"])),
        )
        return ranked[:top_k]

    def search_compile_error(self, error_text: str, language: str, top_k: int = 5) -> dict[str, object]:
        bundle = self.retrieve_compilation_fixes(error_text, language, top_k=top_k)
        imports = self.lookup_imports(
            error_text,
            language,
            top_k=top_k,
            seed_symbols=[record.name for record in bundle.symbols],
        )
        return {
            "bundle": bundle,
            "imports": imports,
        }

    def retrieve_bundle(
        self,
        query: str,
        language: str,
        top_k: int = 5,
        exact_terms: list[str] | None = None,
        preferred_kinds: list[str] | None = None,
    ) -> KnowledgeBundle:
        symbols = self.retrieve_symbols(
            query,
            language,
            top_k=top_k,
            exact_terms=exact_terms,
            preferred_kinds=preferred_kinds,
        )
        seed_symbols = [record.name for record in symbols]
        return KnowledgeBundle(
            symbols=symbols,
            meta_operations=self.retrieve_meta_operations(query, language, top_k=top_k, seed_symbols=seed_symbols),
            examples=self.retrieve_examples(query, language, top_k=top_k, seed_symbols=seed_symbols),
            docs=self.retrieve_docs(query, language, top_k=top_k, seed_symbols=seed_symbols),
        )

    def _exact_symbol_matches(
        self,
        terms: list[str],
        language: str,
        preferred_kinds: list[str] | None = None,
    ) -> list[ApiSymbolRecord]:
        matches: list[ApiSymbolRecord] = []
        for term in terms:
            for record in self.symbol_name_index.get(term.lower(), []):
                if record.language != language:
                    continue
                if self._kind_allowed(record, preferred_kinds):
                    matches.append(record)
        return _dedupe(matches, lambda record: record.symbol_id)

    def _expand_symbols(
        self,
        records: list[ApiSymbolRecord],
        language: str,
        preferred_kinds: list[str] | None = None,
    ) -> list[ApiSymbolRecord]:
        expanded: list[ApiSymbolRecord] = []
        for record in records:
            for neighbor in self.graph_neighbors.get(record.name.lower(), set()):
                for neighbor_record in self.symbol_name_index.get(neighbor, []):
                    if neighbor_record.language != language:
                        continue
                    if self._kind_allowed(neighbor_record, preferred_kinds):
                        expanded.append(neighbor_record)
        return _dedupe(expanded, lambda record: record.symbol_id)

    def _linked_examples(self, seed_symbols: list[str]) -> list[ExampleQueryRecord]:
        linked: list[ExampleQueryRecord] = []
        for symbol in seed_symbols:
            linked.extend(self.example_symbol_index.get(symbol.lower(), []))
        return _dedupe(linked, lambda record: record.example_id)

    def _linked_meta_operations(self, seed_symbols: list[str]) -> list[MetaOperationRecord]:
        linked: list[MetaOperationRecord] = []
        for symbol in seed_symbols:
            linked.extend(self.meta_symbol_index.get(symbol.lower(), []))
        return _dedupe(linked, lambda record: record.op_id)

    def _linked_docs(self, seed_symbols: list[str]) -> list[DocChunkRecord]:
        linked: list[DocChunkRecord] = []
        for symbol in seed_symbols:
            linked.extend(self.doc_symbol_index.get(symbol.lower(), []))
        return _dedupe(linked, lambda record: record.doc_id)

    def _kind_allowed(self, record: ApiSymbolRecord, preferred_kinds: list[str] | None) -> bool:
        if not preferred_kinds:
            return True
        return record.kind in preferred_kinds

    def _load_symbol_graph(self, index_root: Path) -> dict[str, set[str]]:
        graph_path = index_root / self.language / "symbol_graph.json"
        if not graph_path.exists():
            return {}
        edges = json.loads(graph_path.read_text(encoding="utf-8"))
        graph: dict[str, set[str]] = defaultdict(set)
        for edge in edges:
            src = str(edge.get("src", "")).lower()
            dst = str(edge.get("dst", "")).lower()
            if src and dst:
                graph[src].add(dst)
        return graph


def _stage_value(value) -> str:
    return getattr(value, "value", value)
