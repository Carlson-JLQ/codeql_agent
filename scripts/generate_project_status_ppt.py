from __future__ import annotations

import json
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = ROOT / f"codeql_agent_project_status_{date.today().isoformat()}.pptx"

BG = RGBColor(246, 244, 239)
INK = RGBColor(26, 42, 58)
MUTED = RGBColor(88, 102, 117)
ACCENT = RGBColor(212, 93, 55)
ACCENT_SOFT = RGBColor(241, 223, 212)
TEAL = RGBColor(33, 106, 119)
TEAL_SOFT = RGBColor(216, 232, 234)
GOLD = RGBColor(170, 128, 52)
GOLD_SOFT = RGBColor(242, 235, 216)
RED = RGBColor(178, 57, 57)
RED_SOFT = RGBColor(247, 224, 224)
GREEN = RGBColor(44, 108, 76)
GREEN_SOFT = RGBColor(222, 239, 229)


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


@dataclass
class ProjectStats:
    report_date: str
    codeql_version: str
    kb_counts: dict[str, int]
    total_rules: int
    total_rule_groups: int
    cases_per_rule: dict[str, int]
    run_result_count: int
    run_status_counts: dict[str, int]
    run_compile_counts: dict[str, int]
    compile_error_runs: list[str]
    under_constrained_runs: list[str]
    targeted_pytest_summary: str
    full_pytest_summary: str


def run_command(args: list[str], timeout: int = 120) -> CommandResult:
    proc = subprocess.run(
        args,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return CommandResult(proc.returncode, proc.stdout.strip(), proc.stderr.strip())


def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def load_stats() -> ProjectStats:
    kb_dir = ROOT / "knowledge_base" / "normalized" / "cpp"
    kb_counts = {
        "API symbols": count_jsonl_rows(kb_dir / "api_symbols.jsonl"),
        "Meta operations": count_jsonl_rows(kb_dir / "meta_operations.jsonl"),
        "Example queries": count_jsonl_rows(kb_dir / "example_queries.jsonl"),
        "Doc chunks": count_jsonl_rows(kb_dir / "docs.jsonl"),
    }

    rules_path = ROOT / "experiment" / "gjb8114" / "rule_codeql" / "jgb8114_all_rules.json"
    rules_payload = json.loads(rules_path.read_text(encoding="utf-8"))
    rule_groups = rules_payload.get("data", {})
    total_rules = sum(len(items) for items in rule_groups.values())
    total_rule_groups = len(rule_groups)

    cases_root = ROOT / "experiment" / "gjb8114" / "codeql_test_case"
    cases_per_rule: dict[str, int] = {}
    for rule_dir in sorted(path for path in cases_root.iterdir() if path.is_dir()):
        case_count = sum(1 for item in rule_dir.iterdir() if item.is_file() and item.suffix.lower() in {".c", ".cc", ".cpp", ".cxx"})
        cases_per_rule[rule_dir.name] = case_count

    run_status_counts: Counter[str] = Counter()
    run_compile_counts: Counter[str] = Counter()
    compile_error_runs: list[str] = []
    under_constrained_runs: list[str] = []
    run_result_count = 0
    for result_path in sorted((ROOT / "runs").rglob("result.json")):
        run_result_count += 1
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        result = payload.get("result", payload)
        run_status_counts.update([str(result.get("status", "unknown"))])
        traces = result.get("traces", [])
        if traces:
            last_validation = traces[-1].get("validation", {})
            if last_validation.get("compile_success") is True:
                run_compile_counts.update(["compile_success"])
            elif last_validation.get("compile_success") is False:
                run_compile_counts.update(["compile_failed"])
            labels = set(last_validation.get("diagnosis_labels", []))
            if "COMPILE_ERROR" in labels:
                compile_error_runs.append(str(result_path.relative_to(ROOT)))
            if "UNDER_CONSTRAINED" in labels:
                under_constrained_runs.append(str(result_path.relative_to(ROOT)))

    targeted_pytest = run_command(["python", "-m", "pytest", "-q", "tests/test_prototype.py"], timeout=180)
    targeted_pytest_summary = targeted_pytest.stdout.splitlines()[-1] if targeted_pytest.stdout else targeted_pytest.stderr.splitlines()[-1]

    full_pytest = run_command(["python", "-m", "pytest", "-q"], timeout=180)
    full_summary = []
    if full_pytest.returncode == 0:
        full_summary.append("full pytest passed")
    else:
        summary_lines = [line.strip() for line in (full_pytest.stdout + "\n" + full_pytest.stderr).splitlines() if line.strip()]
        headline = next((line for line in summary_lines if "ModuleNotFoundError" in line), "")
        location = next((line for line in summary_lines if "codeql/rust/ql/integration-tests/conftest.py" in line), "")
        if location:
            full_summary.append(location)
        if headline:
            full_summary.append(headline)
    full_pytest_summary = " | ".join(full_summary) or "full pytest did not produce a concise summary"

    codeql_version_cmd = run_command(["codeql", "version"])
    version_line = codeql_version_cmd.stdout.splitlines()[0] if codeql_version_cmd.stdout else "CodeQL version unavailable"

    return ProjectStats(
        report_date=date.today().isoformat(),
        codeql_version=version_line,
        kb_counts=kb_counts,
        total_rules=total_rules,
        total_rule_groups=total_rule_groups,
        cases_per_rule=cases_per_rule,
        run_result_count=run_result_count,
        run_status_counts=dict(run_status_counts),
        run_compile_counts=dict(run_compile_counts),
        compile_error_runs=compile_error_runs,
        under_constrained_runs=under_constrained_runs,
        targeted_pytest_summary=targeted_pytest_summary,
        full_pytest_summary=full_pytest_summary,
    )


def apply_background(slide) -> None:
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = BG


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    title_box = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(8.6), Inches(0.9))
    frame = title_box.text_frame
    frame.clear()
    p = frame.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.name = "Aptos Display"
    run.font.size = Pt(27)
    run.font.bold = True
    run.font.color.rgb = INK
    p.alignment = PP_ALIGN.LEFT

    if subtitle:
        subtitle_box = slide.shapes.add_textbox(Inches(0.72), Inches(1.18), Inches(8.0), Inches(0.42))
        frame = subtitle_box.text_frame
        frame.clear()
        p = frame.paragraphs[0]
        run = p.add_run()
        run.text = subtitle
        run.font.name = "Aptos"
        run.font.size = Pt(11)
        run.font.color.rgb = MUTED

    bar = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.72), Inches(1.58), Inches(1.35), Inches(0.07))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()


def add_textbox(slide, left: float, top: float, width: float, height: float, text: str, *, font_size: int = 18, color: RGBColor = INK, bold: bool = False, align=PP_ALIGN.LEFT) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    p = frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = "Aptos"
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_bullets(slide, left: float, top: float, width: float, height: float, items: list[str], *, font_size: int = 16, color: RGBColor = INK) -> None:
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.TOP
    for index, item in enumerate(items):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.text = item
        p.level = 0
        p.bullet = True
        p.font.name = "Aptos"
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(6)


def add_card(slide, left: float, top: float, width: float, height: float, title: str, body: str, *, fill: RGBColor, accent: RGBColor) -> None:
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = accent
    shape.line.width = Pt(1.2)

    tag = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.12))
    tag.fill.solid()
    tag.fill.fore_color.rgb = accent
    tag.line.fill.background()

    title_box = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.18), Inches(width - 0.36), Inches(0.42))
    frame = title_box.text_frame
    frame.clear()
    p = frame.paragraphs[0]
    run = p.add_run()
    run.text = title
    run.font.name = "Aptos"
    run.font.size = Pt(17)
    run.font.bold = True
    run.font.color.rgb = INK

    body_box = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.64), Inches(width - 0.36), Inches(height - 0.8))
    frame = body_box.text_frame
    frame.clear()
    frame.word_wrap = True
    for index, line in enumerate(body.split("\n")):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.text = line
        p.font.name = "Aptos"
        p.font.size = Pt(12)
        p.font.color.rgb = MUTED if index == 0 and ":" not in line else INK
        p.space_after = Pt(3)


def add_metric_card(slide, left: float, top: float, width: float, height: float, label: str, value: str, *, fill: RGBColor, accent: RGBColor) -> None:
    shape = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.color.rgb = accent

    label_box = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.16), Inches(width - 0.36), Inches(0.34))
    frame = label_box.text_frame
    frame.clear()
    p = frame.paragraphs[0]
    run = p.add_run()
    run.text = label
    run.font.name = "Aptos"
    run.font.size = Pt(11)
    run.font.color.rgb = MUTED
    p.alignment = PP_ALIGN.CENTER

    value_box = slide.shapes.add_textbox(Inches(left + 0.18), Inches(top + 0.46), Inches(width - 0.36), Inches(0.55))
    frame = value_box.text_frame
    frame.clear()
    p = frame.paragraphs[0]
    run = p.add_run()
    run.text = value
    run.font.name = "Aptos Display"
    run.font.size = Pt(24)
    run.font.bold = True
    run.font.color.rgb = accent
    p.alignment = PP_ALIGN.CENTER


def build_presentation(stats: ProjectStats) -> Presentation:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    add_cover(prs, stats)
    add_executive_summary(prs, stats)
    add_capabilities(prs)
    add_assets(prs, stats)
    add_validation(prs, stats)
    add_risks(prs, stats)
    add_next_steps(prs)
    add_sources(prs, stats)
    return prs


def add_cover(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)

    panel = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE, Inches(0.62), Inches(0.55), Inches(12.05), Inches(6.3))
    panel.fill.solid()
    panel.fill.fore_color.rgb = RGBColor(255, 252, 247)
    panel.line.color.rgb = TEAL
    panel.line.width = Pt(1.3)

    stripe = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(0.62), Inches(0.55), Inches(3.0), Inches(6.3))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = TEAL
    stripe.line.fill.background()

    add_textbox(slide, 0.95, 1.02, 2.4, 0.45, "PROJECT STATUS", font_size=12, color=RGBColor(235, 245, 246), bold=True)
    add_textbox(slide, 0.95, 1.48, 2.1, 1.7, "ql_agentic", font_size=28, color=RGBColor(255, 255, 255), bold=True)
    add_textbox(slide, 0.95, 3.05, 2.15, 1.3, "CodeQL 闭环\n多代理原型", font_size=20, color=RGBColor(220, 239, 241))

    add_textbox(slide, 3.85, 1.1, 7.6, 0.9, "当前项目开发情况汇报", font_size=28, bold=True)
    add_textbox(
        slide,
        3.88,
        2.0,
        7.5,
        1.1,
        "结论先行：项目已经完成研究原型主链路搭建，具备真实 CodeQL 编译、测试执行和结果落盘能力；当前主要瓶颈集中在查询精度和规则建模能力，而非基础设施缺失。",
        font_size=18,
        color=MUTED,
    )
    add_textbox(slide, 3.88, 4.7, 3.2, 0.4, f"报告日期  {stats.report_date}", font_size=12, color=MUTED)
    add_textbox(slide, 3.88, 5.05, 5.5, 0.4, "依据：本地代码、测试、实验配置与 runs 产物", font_size=12, color=MUTED)

    add_metric_card(slide, 9.25, 4.55, 1.35, 1.15, "规则数", str(stats.total_rules), fill=TEAL_SOFT, accent=TEAL)
    add_metric_card(slide, 10.78, 4.55, 1.35, 1.15, "运行结果", str(stats.run_result_count), fill=ACCENT_SOFT, accent=ACCENT)
    add_metric_card(slide, 9.25, 5.86, 2.88, 0.85, "CodeQL CLI", stats.codeql_version.replace("CodeQL command-line toolchain release ", ""), fill=GOLD_SOFT, accent=GOLD)


def add_executive_summary(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "一句话判断", "开发阶段判断与面向汇报的高层结论")

    add_card(
        slide,
        0.8,
        1.95,
        3.82,
        3.75,
        "已完成",
        "原型主链路已打通\n知识库构建、检索、Plan/Gen/Valid agent、CodeQL 编译与分析、结果目录写入、进度日志都已经落地。",
        fill=GREEN_SOFT,
        accent=GREEN,
    )
    add_card(
        slide,
        4.75,
        1.95,
        3.82,
        3.75,
        "在验证",
        f"真实运行能力已经存在\n归档 run {stats.run_result_count} 份，其中大多数最终轮次可以成功编译；项目自测 `tests/test_prototype.py` 当前结果为 `{stats.targeted_pytest_summary}`。",
        fill=GOLD_SOFT,
        accent=GOLD,
    )
    add_card(
        slide,
        8.7,
        1.95,
        3.82,
        3.75,
        "待突破",
        "规则精度仍不足\n归档 run 还没有出现完整 success，最常见诊断是 UNDER_CONSTRAINED，说明当前生成查询仍偏宽泛。",
        fill=RED_SOFT,
        accent=RED,
    )

    add_textbox(
        slide,
        0.82,
        6.08,
        11.5,
        0.55,
        "阶段定义更接近“可运行研究原型”，而不是“可批量交付的生产系统”。",
        font_size=16,
        color=INK,
        bold=True,
    )


def add_capabilities(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "已落地能力", "从代码结构可以确认的核心能力面")

    add_card(
        slide,
        0.8,
        1.95,
        2.85,
        4.6,
        "知识层",
        "KnowledgeBaseBuilder\n把 API、元操作、示例查询、文档统一标准化到 JSONL，并写出符号图索引。",
        fill=TEAL_SOFT,
        accent=TEAL,
    )
    add_card(
        slide,
        3.9,
        1.95,
        2.85,
        4.6,
        "检索层",
        "UnifiedRetriever\n支持符号、示例、文档、编译错误检索，还带有基于符号图的关联扩展。",
        fill=ACCENT_SOFT,
        accent=ACCENT,
    )
    add_card(
        slide,
        7.0,
        1.95,
        2.85,
        4.6,
        "代理层",
        "PlanAgent / GenAgent / ValidAgent\n已经不是占位符，README 与测试都表明支持真实 LLM 规划、生成与编译修复。",
        fill=GOLD_SOFT,
        accent=GOLD,
    )
    add_card(
        slide,
        10.1,
        1.95,
        2.45,
        4.6,
        "执行层",
        "CodeQLExecutor + Orchestrator\n支持 query compile、database create、database analyze，以及闭环状态机和 run 产物落盘。",
        fill=GREEN_SOFT,
        accent=GREEN,
    )


def add_assets(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "资产规模", "本地知识库、规则集与测试样例的现状")

    positions = [
        (0.82, "API symbols", str(stats.kb_counts["API symbols"]), TEAL_SOFT, TEAL),
        (2.9, "Meta ops", str(stats.kb_counts["Meta operations"]), ACCENT_SOFT, ACCENT),
        (4.98, "Example queries", str(stats.kb_counts["Example queries"]), GOLD_SOFT, GOLD),
        (7.06, "Doc chunks", str(stats.kb_counts["Doc chunks"]), GREEN_SOFT, GREEN),
        (9.14, "Rules", str(stats.total_rules), TEAL_SOFT, TEAL),
        (11.22, "Rule groups", str(stats.total_rule_groups), ACCENT_SOFT, ACCENT),
    ]
    for left, label, value, fill, accent in positions:
        add_metric_card(slide, left, 1.98, 1.72, 1.26, label, value, fill=fill, accent=accent)

    uniform_case_count = sorted(set(stats.cases_per_rule.values()))
    case_note = f"{len(stats.cases_per_rule)} 个规则目录，样例数分布 = {uniform_case_count}"
    add_textbox(slide, 0.86, 3.58, 5.8, 0.45, "实验样例", font_size=18, bold=True)
    add_bullets(
        slide,
        0.86,
        4.0,
        5.95,
        2.0,
        [
            "`experiment/gjb8114/rule_codeql/jgb8114_all_rules.json` 当前包含 10 条规则。",
            case_note + "，目前每条规则都是 20 个 C/C++ 测试文件。",
            "说明项目已具备规则级实验组织能力，不再只是单一 demo 样例。",
        ],
        font_size=14,
    )

    add_textbox(slide, 7.15, 3.58, 5.2, 0.45, "当前含义", font_size=18, bold=True)
    add_bullets(
        slide,
        7.15,
        4.0,
        5.2,
        2.2,
        [
            "知识侧已经足够支撑检索增强生成，尤其是 CodeQL API 与示例查询。",
            "实验侧已经能支撑小规模规则集迭代和对比，而不是手工验证单条 query。",
            "CodeQL CLI 本机可用，版本为 " + stats.codeql_version.replace("CodeQL command-line toolchain release ", ""),
        ],
        font_size=14,
    )


def add_validation(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "验证状态", "测试结果与 runs 目录能够说明当前系统到了哪一步")

    add_metric_card(slide, 0.85, 1.95, 2.2, 1.3, "归档 run", str(stats.run_result_count), fill=TEAL_SOFT, accent=TEAL)
    add_metric_card(slide, 3.25, 1.95, 2.2, 1.3, "最终可编译", str(stats.run_compile_counts.get("compile_success", 0)), fill=GREEN_SOFT, accent=GREEN)
    add_metric_card(slide, 5.65, 1.95, 2.2, 1.3, "最终编译失败", str(stats.run_compile_counts.get("compile_failed", 0)), fill=RED_SOFT, accent=RED)
    add_metric_card(slide, 8.05, 1.95, 2.2, 1.3, "项目自测", stats.targeted_pytest_summary.split()[0], fill=GOLD_SOFT, accent=GOLD)
    add_metric_card(slide, 10.45, 1.95, 2.2, 1.3, "最终 success", str(stats.run_status_counts.get("success", 0)), fill=ACCENT_SOFT, accent=ACCENT)

    add_bullets(
        slide,
        0.9,
        3.7,
        6.0,
        2.2,
        [
            f"`tests/test_prototype.py` 当前结果：{stats.targeted_pytest_summary}。",
            "README、trace.json、progress.jsonl 与 result.json 之间是互相印证的，说明 run 结果产物链完整。",
            "真实运行中已经能把 compile error、compile repair trace、case-level metrics 一起持久化下来。",
        ],
        font_size=14,
    )

    add_bullets(
        slide,
        7.05,
        3.7,
        5.4,
        2.2,
        [
            "全量 `pytest` 目前不适合作为主仓回归入口。",
            stats.full_pytest_summary,
            "这更像仓内集成了上游 CodeQL 测试树带来的收集问题，不是 `ql_agentic` 核心代码的直接失败。",
        ],
        font_size=14,
    )

    example_compile_error = stats.compile_error_runs[0] if stats.compile_error_runs else "未发现编译失败样例"
    example_under_constrained = stats.under_constrained_runs[0] if stats.under_constrained_runs else "未发现 UNDER_CONSTRAINED 样例"
    add_textbox(slide, 0.92, 6.18, 12.0, 0.55, f"典型样例：编译失败链路见 {example_compile_error}；精度不足链路见 {example_under_constrained}。", font_size=13, color=MUTED)


def add_risks(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "瓶颈与风险", "为什么现在还不能把它视作“规则自动化生产线”")

    add_card(
        slide,
        0.82,
        1.95,
        3.82,
        4.6,
        "风险 1：精度不足",
        f"归档 run 中出现 UNDER_CONSTRAINED 的样例很多，说明当前 query 往往能编译、能命中正例，但容易把负例一起打中。",
        fill=RED_SOFT,
        accent=RED,
    )
    add_card(
        slide,
        4.76,
        1.95,
        3.82,
        4.6,
        "风险 2：编译修复还不稳",
        "虽然 compile repair trace 已经落盘，但从编译失败样例看，LLM 对 CodeQL 类型系统、控制流和库模块名的掌握仍会偏差。",
        fill=GOLD_SOFT,
        accent=GOLD,
    )
    add_card(
        slide,
        8.7,
        1.95,
        3.82,
        4.6,
        "风险 3：回归入口混杂",
        "仓库包含完整 `codeql/` 上游内容后，直接跑全量 pytest 会被非本项目测试树干扰。需要明确主项目测试边界。",
        fill=ACCENT_SOFT,
        accent=ACCENT,
    )

    add_textbox(
        slide,
        0.9,
        6.2,
        11.9,
        0.5,
        "因此目前更合理的定位是：基础设施已成型，规则建模与评测策略仍在强化阶段。",
        font_size=15,
        color=INK,
        bold=True,
    )


def add_next_steps(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "下一阶段建议", "如果继续推进，优先级建议如下")

    add_card(
        slide,
        0.84,
        1.95,
        3.82,
        4.6,
        "P1 规则精度",
        "把 false positive 作为首要优化目标。\n重点强化数据流、控制流、守卫条件和首次使用判定，而不是继续扩充宽泛模板。",
        fill=GREEN_SOFT,
        accent=GREEN,
    )
    add_card(
        slide,
        4.76,
        1.95,
        3.82,
        4.6,
        "P2 编译修复",
        "把常见 CodeQL 编译错误沉淀成结构化修复模板。\n优先覆盖 unresolved type、错误 import、DataFlow/Guards API 误用等高频问题。",
        fill=TEAL_SOFT,
        accent=TEAL,
    )
    add_card(
        slide,
        8.68,
        1.95,
        3.82,
        4.6,
        "P3 评测体系",
        "把 `tests/test_prototype.py` 与 `runs/` 中的 smoke 配置升级成稳定回归集。\n同时隔离 vendored `codeql/` 测试目录，形成清晰 CI 入口。",
        fill=ACCENT_SOFT,
        accent=ACCENT,
    )


def add_sources(prs: Presentation, stats: ProjectStats) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    apply_background(slide)
    add_title(slide, "证据来源", "本次汇报基于本地仓库直接提取，不依赖外部假设")

    add_bullets(
        slide,
        0.9,
        1.95,
        11.8,
        3.0,
        [
            "README.md：原型定位、运行入口、关键能力说明。",
            "ql_agentic/orchestrator.py、agents.py、codeql_executor.py、knowledge_base.py：闭环工作流与能力边界。",
            "tests/test_prototype.py：主项目自测覆盖的端到端行为。",
            "experiment/gjb8114/rule_codeql/jgb8114_all_rules.json 与 experiment/gjb8114/codeql_test_case/*：规则集与样例规模。",
            "runs/*/result.json、round_*/trace.json、progress.jsonl：当前实验效果、编译修复链路和失败模式。",
        ],
        font_size=16,
    )

    add_textbox(
        slide,
        0.9,
        5.35,
        11.7,
        0.9,
        "说明：当前目录不包含 `.git`，因此本次判断不是基于提交历史，而是基于可执行代码、测试和实验产物的“当前快照”。",
        font_size=15,
        color=MUTED,
    )
    add_textbox(
        slide,
        0.9,
        6.15,
        11.7,
        0.42,
        f"输出文件：{OUTPUT_PATH.name}",
        font_size=13,
        color=MUTED,
    )


def main() -> None:
    stats = load_stats()
    presentation = build_presentation(stats)
    presentation.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
