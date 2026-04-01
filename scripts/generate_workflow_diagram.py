from __future__ import annotations

from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_SVG = ROOT / "ql_agentic_workflow_figure.svg"
OUTPUT_PNG = ROOT / "ql_agentic_workflow_figure.png"

W = 1840
H = 1120
PNG_SCALE = 2

PALETTE = {
    "bg": "#fbfcfe",
    "ink": "#1e2a36",
    "muted": "#5a6675",
    "line": "#d7dee9",
    "shadow": "#00000014",
    "blue_fill": "#edf4ff",
    "blue_stroke": "#4f79bf",
    "teal_fill": "#e8f6f3",
    "teal_stroke": "#1c8b78",
    "orange_fill": "#fff1e6",
    "orange_stroke": "#d97a1f",
    "red_fill": "#fff0f0",
    "red_stroke": "#c85a5a",
    "green_fill": "#edf8ef",
    "green_stroke": "#4a9d60",
    "panel_stroke": "#d7dee9",
    "dash": "#7f8fa6",
}

SVG_FONT_STACK = "Noto Sans CJK SC, Noto Sans CJK TC, Microsoft YaHei, PingFang SC, Arial, sans-serif"
FONT_REGULAR = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
FONT_INDEX_SC = 2


def rect(
    x: int,
    y: int,
    w: int,
    h: int,
    fill: str,
    stroke: str,
    *,
    rx: int = 24,
    stroke_width: int = 2,
    shadow: bool = False,
    dashed: bool = False,
) -> str:
    attrs = [
        f'x="{x}"',
        f'y="{y}"',
        f'width="{w}"',
        f'height="{h}"',
        f'rx="{rx}"',
        f'fill="{fill}"',
        f'stroke="{stroke}"',
        f'stroke-width="{stroke_width}"',
    ]
    if shadow:
        attrs.append('filter="url(#shadow)"')
    if dashed:
        attrs.append('stroke-dasharray="10 8"')
    return f"<rect {' '.join(attrs)} />"


def line(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    stroke: str,
    *,
    stroke_width: int = 3,
    dashed: bool = False,
    marker_end: bool = True,
) -> str:
    attrs = [
        f'x1="{x1}"',
        f'y1="{y1}"',
        f'x2="{x2}"',
        f'y2="{y2}"',
        f'stroke="{stroke}"',
        f'stroke-width="{stroke_width}"',
        'fill="none"',
        'stroke-linecap="round"',
    ]
    if dashed:
        attrs.append('stroke-dasharray="10 8"')
    if marker_end:
        attrs.append('marker-end="url(#arrow)"')
    return f"<line {' '.join(attrs)} />"


def path(
    d: str,
    stroke: str,
    *,
    stroke_width: int = 3,
    dashed: bool = False,
    marker_end: bool = True,
    fill: str = "none",
) -> str:
    attrs = [
        f'd="{d}"',
        f'stroke="{stroke}"',
        f'stroke-width="{stroke_width}"',
        f'fill="{fill}"',
        'stroke-linecap="round"',
        'stroke-linejoin="round"',
    ]
    if dashed:
        attrs.append('stroke-dasharray="10 8"')
    if marker_end:
        attrs.append('marker-end="url(#arrow)"')
    return f"<path {' '.join(attrs)} />"


def text(
    x: int,
    y: int,
    lines: list[str],
    *,
    size: int = 26,
    color: str | None = None,
    weight: int = 500,
    anchor: str = "start",
    family: str = SVG_FONT_STACK,
    line_gap: float = 1.28,
) -> str:
    if not lines:
        return ""
    color = color or PALETTE["ink"]
    dy = int(size * line_gap)
    tspans = []
    for idx, item in enumerate(lines):
        if idx == 0:
            tspans.append(f'<tspan x="{x}" dy="0">{escape(item)}</tspan>')
        else:
            tspans.append(f'<tspan x="{x}" dy="{dy}">{escape(item)}</tspan>')
    return (
        f'<text x="{x}" y="{y}" fill="{color}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" text-anchor="{anchor}" dominant-baseline="hanging">'
        + "".join(tspans)
        + "</text>"
    )


def pill(x: int, y: int, w: int, h: int, label: str, fill: str, stroke: str) -> str:
    return (
        rect(x, y, w, h, fill=fill, stroke=stroke, rx=h // 2, stroke_width=2)
        + text(x + w // 2, y + 9, [label], size=18, color=stroke, weight=700, anchor="middle")
    )


def box(
    x: int,
    y: int,
    w: int,
    h: int,
    title_lines: list[str],
    body_lines: list[str],
    fill: str,
    stroke: str,
    *,
    title_fill: str | None = None,
    title_size: int = 19,
    body_size: int = 15,
    dashed: bool = False,
) -> str:
    title_fill = title_fill or stroke
    pieces = [
        rect(x, y, w, h, fill=fill, stroke=stroke, rx=22, shadow=True, dashed=dashed),
        rect(x + 12, y + 12, w - 24, 42, fill=title_fill, stroke=title_fill, rx=14, stroke_width=1),
        text(x + 28, y + 19, title_lines, size=title_size, color="#ffffff", weight=700),
    ]
    if body_lines:
        pieces.append(text(x + 26, y + 72, body_lines, size=body_size, color=PALETTE["ink"], weight=500))
    return "".join(pieces)


def diamond(cx: int, cy: int, size: int, fill: str, stroke: str, label: list[str]) -> str:
    half = size // 2
    points = f"{cx},{cy-half} {cx+half},{cy} {cx},{cy+half} {cx-half},{cy}"
    return (
        f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" stroke-width="2" filter="url(#shadow)" />'
        + text(cx, cy - 20, label, size=17, color=stroke, weight=800, anchor="middle")
    )


def build_svg() -> str:
    parts: list[str] = []
    parts.append(
        f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<defs>
  <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
    <feDropShadow dx="0" dy="8" stdDeviation="10" flood-color="{PALETTE["shadow"]}" />
  </filter>
  <marker id="arrow" markerWidth="14" markerHeight="14" refX="10" refY="7" orient="auto" markerUnits="strokeWidth">
    <path d="M 0 0 L 14 7 L 0 14 z" fill="{PALETTE["ink"]}" />
  </marker>
</defs>
<rect x="0" y="0" width="{W}" height="{H}" fill="{PALETTE["bg"]}" />
'''
    )

    parts.append(text(56, 40, ["ql_agentic 闭环工作流"], size=34, weight=800))
    parts.append(
        text(
            58,
            88,
            [
                "面向科研汇报的当前流程总览：输入配置、知识准备、多代理合成、CodeQL 验证、",
                "反馈驱动迭代，以及运行产物落盘。",
            ],
            size=18,
            color=PALETTE["muted"],
            weight=400,
        )
    )
    parts.append(path("M 56 126 L 274 126", stroke=PALETTE["orange_stroke"], stroke_width=6, marker_end=False))

    parts.append(rect(40, 150, 320, 920, fill="#f8fbff", stroke=PALETTE["panel_stroke"], rx=30))
    parts.append(rect(390, 150, 1050, 920, fill="#fffefd", stroke=PALETTE["panel_stroke"], rx=30))
    parts.append(rect(1470, 150, 330, 920, fill="#f8fcf8", stroke=PALETTE["panel_stroke"], rx=30))

    parts.append(pill(72, 172, 160, 36, "输入与资产", PALETTE["blue_fill"], PALETTE["blue_stroke"]))
    parts.append(pill(430, 172, 220, 36, "闭环运行时", PALETTE["orange_fill"], PALETTE["orange_stroke"]))
    parts.append(pill(1502, 172, 190, 36, "产物与结果", PALETTE["green_fill"], PALETTE["green_stroke"]))

    parts.append(
        box(
            68,
            230,
            264,
            116,
            ["实验入口"],
            ["CLI / 实验 JSON", "加载 RuleSpec 与 RunConfig", "确定 run_name 与轮次限制"],
            PALETTE["blue_fill"],
            PALETTE["blue_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            68,
            376,
            264,
            104,
            ["测试集"],
            ["正例 + 反例样例", "C/C++ 源文件或数据库"],
            PALETTE["blue_fill"],
            PALETTE["blue_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            68,
            520,
            264,
            162,
            ["源知识资产"],
            ["cpp_api.json", "codeql_query_op.json", "codeql_code_cpp.json", "语言指南 rst 文档"],
            PALETTE["teal_fill"],
            PALETTE["teal_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            68,
            718,
            264,
            114,
            ["知识库构建"],
            ["规范化原始资产", "写出符号图索引", "生成 JSONL 记录"],
            PALETTE["teal_fill"],
            PALETTE["teal_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            68,
            868,
            264,
            148,
            ["标准化知识库"],
            ["api_symbols.jsonl", "meta_operations.jsonl", "example_queries.jsonl", "docs.jsonl"],
            PALETTE["teal_fill"],
            PALETTE["teal_stroke"],
            body_size=14,
        )
    )

    parts.append(
        box(
            426,
            226,
            978,
            96,
            ["编排器 Orchestrator"],
            [
                "状态机：INIT -> PLAN -> GENERATE -> VALIDATE_COMPILE",
                "-> COMPILE_REPAIR_LOOP -> VALIDATE_TEST -> REVISE -> SUCCESS / STOP",
            ],
            "#fff8ef",
            PALETTE["orange_stroke"],
            title_fill=PALETTE["orange_stroke"],
            body_size=13,
        )
    )

    parts.append(
        box(
            426,
            356,
            250,
            96,
            ["LLMClient"],
            ["OpenAI 兼容客户端", "供规划 / 生成 / 修复使用"],
            PALETTE["blue_fill"],
            PALETTE["blue_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            426,
            478,
            250,
            84,
            ["PythonToolSandbox"],
            ["可选 Python 工具", "在生成阶段调用"],
            PALETTE["blue_fill"],
            PALETTE["blue_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            426,
            594,
            250,
            172,
            ["统一检索器 UnifiedRetriever"],
            ["排序检索 + 精确匹配 + 图扩展", "符号 / 示例 / 元操作 / 文档", "也可检索编译修复知识"],
            PALETTE["teal_fill"],
            PALETTE["teal_stroke"],
            title_size=17,
            body_size=14,
        )
    )

    parts.append(
        box(
            736,
            356,
            620,
            122,
            ["1. 规划代理 PlanAgent"],
            ["结合规则、测试、previous_query 与", "ValidationFeedback 生成子目标计划", "输出：repair_focus / notes / subgoals"],
            "#fff4e9",
            PALETTE["orange_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            736,
            510,
            620,
            186,
            ["2. 生成代理 GenAgent"],
            [
                "按子目标检索知识，并起草 / 修订候选查询",
                "后端：operator-plan、LLM 路径、启发式回退",
                "支持 compile-in-the-loop 与 Python 工具",
                "输出：CandidateQuery、KnowledgeBundle 与 tool traces",
            ],
            "#fff4e9",
            PALETTE["orange_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            736,
            730,
            620,
            228,
            ["3. 验证代理 ValidAgent + CodeQLExecutor"],
            [
                "落盘 query -> codeql query compile",
                "若编译失败：检索修复知识 -> LLM / 启发式修复 -> 重试",
                "若编译成功：ensure DB -> codeql database analyze 测试集",
                "输出：tp/fp/tn/fn、失败样例、compile_error_history、diagnosis_labels",
            ],
            "#fff4e9",
            PALETTE["orange_stroke"],
            title_size=18,
            body_size=14,
        )
    )

    chip_specs = [
        (766, 915, 122, "编译"),
        (904, 915, 150, "修复循环"),
        (1070, 915, 124, "分析 DB"),
        (1210, 915, 116, "指标"),
    ]
    for x, y, w, label in chip_specs:
        parts.append(rect(x, y, w, 28, fill="#ffffff", stroke=PALETTE["orange_stroke"], rx=14, stroke_width=2))
        parts.append(text(x + w // 2, y + 5, [label], size=14, color=PALETTE["orange_stroke"], weight=700, anchor="middle"))

    parts.append(
        box(
            736,
            970,
            448,
            88,
            ["4. 反馈更新"],
            [],
            PALETTE["red_fill"],
            PALETTE["red_stroke"],
            title_fill=PALETTE["red_stroke"],
        )
    )
    parts.append(diamond(1274, 1014, 110, fill="#fff7ea", stroke=PALETTE["orange_stroke"], label=["下一步", "动作?"]))

    parts.append(
        box(
            1498,
            240,
            274,
            180,
            ["评估信号"],
            ["compile_success", "tp / fp / tn / fn", "failed_cases", "diagnosis_labels", "compile_error_history"],
            PALETTE["green_fill"],
            PALETTE["green_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            1498,
            472,
            274,
            236,
            ["落盘运行产物"],
            ["final_query.ql", "round_k/candidate.ql", "round_k/trace.json", "progress.jsonl", "status.json", "result.json"],
            PALETTE["green_fill"],
            PALETTE["green_stroke"],
            body_size=14,
        )
    )
    parts.append(
        box(
            1498,
            760,
            274,
            216,
            ["终止状态"],
            ["成功则 STOP", "或因停滞 / 达到最大轮次而停止", "常见回流原因：", "编译失败或查询过宽"],
            PALETTE["green_fill"],
            PALETTE["green_stroke"],
            body_size=14,
        )
    )

    parts.append(line(200, 482, 200, 520, PALETTE["ink"]))
    parts.append(line(200, 682, 200, 718, PALETTE["ink"]))
    parts.append(line(200, 832, 200, 868, PALETTE["ink"]))
    parts.append(line(332, 286, 426, 274, PALETTE["ink"]))
    parts.append(line(332, 430, 736, 822, PALETTE["ink"]))
    parts.append(line(332, 942, 426, 680, PALETTE["ink"]))

    parts.append(line(916, 322, 916, 356, PALETTE["ink"]))
    parts.append(line(1046, 478, 1046, 510, PALETTE["ink"]))
    parts.append(line(1046, 696, 1046, 730, PALETTE["ink"]))
    parts.append(line(1046, 958, 1046, 970, PALETTE["ink"]))
    parts.append(line(1184, 1014, 1219, 1014, PALETTE["ink"]))

    parts.append(line(676, 404, 736, 404, PALETTE["dash"], dashed=True))
    parts.append(line(676, 436, 736, 590, PALETTE["dash"], dashed=True))
    parts.append(line(676, 452, 736, 810, PALETTE["dash"], dashed=True))
    parts.append(line(676, 520, 736, 604, PALETTE["dash"], dashed=True))
    parts.append(line(676, 680, 736, 414, PALETTE["dash"], dashed=True))
    parts.append(line(676, 680, 736, 604, PALETTE["dash"], dashed=True))
    parts.append(line(676, 680, 736, 814, PALETTE["dash"], dashed=True))

    parts.append(line(1356, 844, 1498, 330, PALETTE["ink"]))
    parts.append(line(1329, 1014, 1498, 590, PALETTE["ink"]))
    parts.append(line(1635, 420, 1635, 472, PALETTE["ink"]))
    parts.append(line(1635, 708, 1635, 760, PALETTE["ink"]))

    parts.append(
        path(
            "M 1274 959 C 1380 905, 1394 310, 1060 310 L 916 310 L 916 344",
            stroke=PALETTE["red_stroke"],
            stroke_width=4,
        )
    )
    parts.append(text(1270, 632, ["重新规划 / 生成"], size=16, color=PALETTE["red_stroke"], weight=700))
    parts.append(text(1356, 988, ["停止"], size=16, color=PALETTE["orange_stroke"], weight=700))

    parts.append(rect(426, 800, 250, 176, fill="#ffffff", stroke=PALETTE["line"], rx=20, stroke_width=2))
    parts.append(text(448, 820, ["当前重点"], size=18, weight=800))
    parts.append(
        text(
            448,
            860,
            ["基础设施已经形成闭环：", "知识准备、检索、规划、生成、", "真实 CodeQL 验证与结果落盘。", "当前主要瓶颈是查询精度。"],
            size=15,
            color=PALETTE["muted"],
            weight=500,
        )
    )
    parts.append(
        text(
            56,
            1082,
            ["图意：概括当前仓库的工作流程，可直接用于论文、汇报或技术分享。"],
            size=15,
            color=PALETTE["muted"],
            weight=400,
        )
    )

    parts.append("</svg>")
    return "".join(parts)


def render_png() -> None:
    from PIL import Image, ImageDraw, ImageFont

    def s(value: int | float) -> int:
        return int(round(value * PNG_SCALE))

    def rgb(value: str, alpha: int = 255) -> tuple[int, int, int, int]:
        value = value.lstrip("#")
        return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4)) + (alpha,)

    def load_font(size: int, bold: bool = False):
        path = FONT_BOLD if bold else FONT_REGULAR
        return ImageFont.truetype(path, size=s(size), index=FONT_INDEX_SC)

    def draw_text(
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        lines: list[str],
        *,
        size: int = 24,
        color: str | None = None,
        bold: bool = False,
        anchor: str = "la",
        spacing: int = 8,
    ) -> None:
        if not lines:
            return
        draw.multiline_text(
            (s(x), s(y)),
            "\n".join(lines),
            fill=rgb(color or PALETTE["ink"]),
            font=load_font(size, bold),
            spacing=s(spacing),
            anchor=anchor,
        )

    def rounded_rect(
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        w: int,
        h: int,
        *,
        fill: str,
        outline: str,
        radius: int = 24,
        width: int = 2,
        shadow: bool = False,
    ) -> None:
        x1, y1, x2, y2 = s(x), s(y), s(x + w), s(y + h)
        radius_px = s(radius)
        width_px = max(1, s(width))
        if shadow:
            draw.rounded_rectangle(
                (x1 + s(4), y1 + s(5), x2 + s(4), y2 + s(5)),
                radius=radius_px,
                fill=rgb("#000000", 10),
            )
        draw.rounded_rectangle((x1, y1, x2, y2), radius=radius_px, fill=rgb(fill), outline=rgb(outline), width=width_px)

    def arrow(
        draw: ImageDraw.ImageDraw,
        p1: tuple[int, int],
        p2: tuple[int, int],
        color: str,
        *,
        width: int = 4,
        dashed: bool = False,
    ) -> None:
        import math

        x1, y1 = s(p1[0]), s(p1[1])
        x2, y2 = s(p2[0]), s(p2[1])
        width_px = max(1, s(width))
        if dashed:
            steps = 14
            for i in range(steps):
                if i % 2 == 0:
                    xa = x1 + (x2 - x1) * i / steps
                    ya = y1 + (y2 - y1) * i / steps
                    xb = x1 + (x2 - x1) * (i + 1) / steps
                    yb = y1 + (y2 - y1) * (i + 1) / steps
                    draw.line((xa, ya, xb, yb), fill=rgb(color), width=width_px)
        else:
            draw.line((x1, y1, x2, y2), fill=rgb(color), width=width_px)
        angle = math.atan2(y2 - y1, x2 - x1)
        head = s(12)
        a1 = angle + math.radians(150)
        a2 = angle - math.radians(150)
        p3 = (x2 + head * math.cos(a1), y2 + head * math.sin(a1))
        p4 = (x2 + head * math.cos(a2), y2 + head * math.sin(a2))
        draw.polygon([(x2, y2), p3, p4], fill=rgb(color))

    def poly_arrow(draw: ImageDraw.ImageDraw, points: list[tuple[int, int]], color: str, *, width: int = 4) -> None:
        scaled = [(s(x), s(y)) for x, y in points]
        width_px = max(1, s(width))
        for a, b in zip(scaled, scaled[1:]):
            draw.line((a[0], a[1], b[0], b[1]), fill=rgb(color), width=width_px)
        arrow(draw, points[-2], points[-1], color, width=width)

    def simple_box(
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        w: int,
        h: int,
        title_lines: list[str],
        body_lines: list[str],
        fill: str,
        stroke: str,
        *,
        title_fill: str | None = None,
        title_size: int = 19,
        body_size: int = 15,
    ) -> None:
        title_fill = title_fill or stroke
        rounded_rect(draw, x, y, w, h, fill=fill, outline=stroke, radius=22, shadow=True)
        draw.rounded_rectangle(
            (s(x + 12), s(y + 12), s(x + w - 12), s(y + 54)),
            radius=s(14),
            fill=rgb(title_fill),
        )
        draw_text(draw, x + 28, y + 19, title_lines, size=title_size, color="#ffffff", bold=True)
        if body_lines:
            draw_text(draw, x + 26, y + 72, body_lines, size=body_size, color=PALETTE["ink"], spacing=6)

    def simple_pill(draw: ImageDraw.ImageDraw, x: int, y: int, w: int, h: int, label: str, fill: str, stroke: str) -> None:
        draw.rounded_rectangle(
            (s(x), s(y), s(x + w), s(y + h)),
            radius=s(h // 2),
            fill=rgb(fill),
            outline=rgb(stroke),
            width=max(1, s(2)),
        )
        draw_text(draw, x + w // 2, y + 9, [label], size=18, color=stroke, bold=True, anchor="ma")

    def simple_diamond(draw: ImageDraw.ImageDraw, cx: int, cy: int, size: int, fill: str, stroke: str, lines: list[str]) -> None:
        half = size // 2
        pts = [(s(cx), s(cy - half)), (s(cx + half), s(cy)), (s(cx), s(cy + half)), (s(cx - half), s(cy))]
        draw.polygon(pts, fill=rgb(fill), outline=rgb(stroke))
        draw_text(draw, cx, cy - 18, lines, size=17, color=stroke, bold=True, anchor="ma", spacing=4)

    image = Image.new("RGBA", (s(W), s(H)), rgb(PALETTE["bg"]))
    draw = ImageDraw.Draw(image)

    draw.rectangle((0, 0, s(W), s(H)), fill=rgb(PALETTE["bg"]))
    draw_text(draw, 56, 40, ["ql_agentic 闭环工作流"], size=34, bold=True)
    draw_text(
        draw,
        58,
        88,
        ["面向科研汇报的当前流程总览：输入配置、知识准备、多代理合成、CodeQL 验证、", "反馈驱动迭代，以及运行产物落盘。"],
        size=18,
        color=PALETTE["muted"],
        spacing=6,
    )
    draw.line((s(56), s(126), s(274), s(126)), fill=rgb(PALETTE["orange_stroke"]), width=s(6))

    rounded_rect(draw, 40, 150, 320, 920, fill="#f8fbff", outline=PALETTE["panel_stroke"], radius=30)
    rounded_rect(draw, 390, 150, 1050, 920, fill="#fffefd", outline=PALETTE["panel_stroke"], radius=30)
    rounded_rect(draw, 1470, 150, 330, 920, fill="#f8fcf8", outline=PALETTE["panel_stroke"], radius=30)

    simple_pill(draw, 72, 172, 160, 36, "输入与资产", PALETTE["blue_fill"], PALETTE["blue_stroke"])
    simple_pill(draw, 430, 172, 220, 36, "闭环运行时", PALETTE["orange_fill"], PALETTE["orange_stroke"])
    simple_pill(draw, 1502, 172, 190, 36, "产物与结果", PALETTE["green_fill"], PALETTE["green_stroke"])

    simple_box(draw, 68, 230, 264, 116, ["实验入口"], ["CLI / 实验 JSON", "加载 RuleSpec 与 RunConfig", "确定 run_name 与轮次限制"], PALETTE["blue_fill"], PALETTE["blue_stroke"], body_size=14)
    simple_box(draw, 68, 376, 264, 104, ["测试集"], ["正例 + 反例样例", "C/C++ 源文件或数据库"], PALETTE["blue_fill"], PALETTE["blue_stroke"], body_size=14)
    simple_box(draw, 68, 520, 264, 162, ["源知识资产"], ["cpp_api.json", "codeql_query_op.json", "codeql_code_cpp.json", "语言指南 rst 文档"], PALETTE["teal_fill"], PALETTE["teal_stroke"], body_size=14)
    simple_box(draw, 68, 718, 264, 114, ["知识库构建"], ["规范化原始资产", "写出符号图索引", "生成 JSONL 记录"], PALETTE["teal_fill"], PALETTE["teal_stroke"], body_size=14)
    simple_box(draw, 68, 868, 264, 148, ["标准化知识库"], ["api_symbols.jsonl", "meta_operations.jsonl", "example_queries.jsonl", "docs.jsonl"], PALETTE["teal_fill"], PALETTE["teal_stroke"], body_size=14)

    simple_box(
        draw,
        426,
        226,
        978,
        96,
        ["编排器 Orchestrator"],
        ["状态机：INIT -> PLAN -> GENERATE -> VALIDATE_COMPILE", "-> COMPILE_REPAIR_LOOP -> VALIDATE_TEST -> REVISE -> SUCCESS / STOP"],
        "#fff8ef",
        PALETTE["orange_stroke"],
        title_fill=PALETTE["orange_stroke"],
        body_size=13,
    )
    simple_box(draw, 426, 356, 250, 96, ["LLMClient"], ["OpenAI 兼容客户端", "供规划 / 生成 / 修复使用"], PALETTE["blue_fill"], PALETTE["blue_stroke"], body_size=14)
    simple_box(draw, 426, 478, 250, 84, ["PythonToolSandbox"], ["可选 Python 工具", "在生成阶段调用"], PALETTE["blue_fill"], PALETTE["blue_stroke"], body_size=14)
    simple_box(draw, 426, 594, 250, 172, ["统一检索器 UnifiedRetriever"], ["排序检索 + 精确匹配 + 图扩展", "符号 / 示例 / 元操作 / 文档", "也可检索编译修复知识"], PALETTE["teal_fill"], PALETTE["teal_stroke"], title_size=17, body_size=14)
    simple_box(draw, 736, 356, 620, 122, ["1. 规划代理 PlanAgent"], ["结合规则、测试、previous_query 与", "ValidationFeedback 生成子目标计划", "输出：repair_focus / notes / subgoals"], "#fff4e9", PALETTE["orange_stroke"], body_size=14)
    simple_box(draw, 736, 510, 620, 186, ["2. 生成代理 GenAgent"], ["按子目标检索知识，并起草 / 修订候选查询", "后端：operator-plan、LLM 路径、启发式回退", "支持 compile-in-the-loop 与 Python 工具", "输出：CandidateQuery、KnowledgeBundle 与 tool traces"], "#fff4e9", PALETTE["orange_stroke"], body_size=14)
    simple_box(draw, 736, 730, 620, 228, ["3. 验证代理 ValidAgent + CodeQLExecutor"], ["落盘 query -> codeql query compile", "若编译失败：检索修复知识 -> LLM / 启发式修复 -> 重试", "若编译成功：ensure DB -> codeql database analyze 测试集", "输出：tp/fp/tn/fn、失败样例、compile_error_history、diagnosis_labels"], "#fff4e9", PALETTE["orange_stroke"], title_size=18, body_size=14)
    simple_box(draw, 736, 970, 448, 88, ["4. 反馈更新"], [], PALETTE["red_fill"], PALETTE["red_stroke"], title_fill=PALETTE["red_stroke"])
    simple_diamond(draw, 1274, 1014, 110, "#fff7ea", PALETTE["orange_stroke"], ["下一步", "动作?"])

    for x, y, w, label in [(766, 915, 122, "编译"), (904, 915, 150, "修复循环"), (1070, 915, 124, "分析 DB"), (1210, 915, 116, "指标")]:
        draw.rounded_rectangle((s(x), s(y), s(x + w), s(y + 28)), radius=s(14), fill=rgb("#ffffff"), outline=rgb(PALETTE["orange_stroke"]), width=max(1, s(2)))
        draw_text(draw, x + w // 2, y + 5, [label], size=14, color=PALETTE["orange_stroke"], bold=True, anchor="ma", spacing=4)

    simple_box(draw, 1498, 240, 274, 180, ["评估信号"], ["compile_success", "tp / fp / tn / fn", "failed_cases", "diagnosis_labels", "compile_error_history"], PALETTE["green_fill"], PALETTE["green_stroke"], body_size=14)
    simple_box(draw, 1498, 472, 274, 236, ["落盘运行产物"], ["final_query.ql", "round_k/candidate.ql", "round_k/trace.json", "progress.jsonl", "status.json", "result.json"], PALETTE["green_fill"], PALETTE["green_stroke"], body_size=14)
    simple_box(draw, 1498, 760, 274, 216, ["终止状态"], ["成功则 STOP", "或因停滞 / 达到最大轮次而停止", "常见回流原因：", "编译失败或查询过宽"], PALETTE["green_fill"], PALETTE["green_stroke"], body_size=14)

    arrow(draw, (200, 482), (200, 520), PALETTE["ink"])
    arrow(draw, (200, 682), (200, 718), PALETTE["ink"])
    arrow(draw, (200, 832), (200, 868), PALETTE["ink"])
    arrow(draw, (332, 286), (426, 274), PALETTE["ink"])
    arrow(draw, (332, 430), (736, 822), PALETTE["ink"])
    arrow(draw, (332, 942), (426, 680), PALETTE["ink"])
    arrow(draw, (916, 322), (916, 356), PALETTE["ink"])
    arrow(draw, (1046, 478), (1046, 510), PALETTE["ink"])
    arrow(draw, (1046, 696), (1046, 730), PALETTE["ink"])
    arrow(draw, (1046, 958), (1046, 970), PALETTE["ink"])
    arrow(draw, (1184, 1014), (1219, 1014), PALETTE["ink"])

    arrow(draw, (676, 404), (736, 404), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 436), (736, 590), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 452), (736, 810), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 520), (736, 604), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 680), (736, 414), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 680), (736, 604), PALETTE["dash"], dashed=True)
    arrow(draw, (676, 680), (736, 814), PALETTE["dash"], dashed=True)

    arrow(draw, (1356, 844), (1498, 330), PALETTE["ink"])
    arrow(draw, (1329, 1014), (1498, 590), PALETTE["ink"])
    arrow(draw, (1635, 420), (1635, 472), PALETTE["ink"])
    arrow(draw, (1635, 708), (1635, 760), PALETTE["ink"])

    poly_arrow(draw, [(1274, 959), (1394, 905), (1394, 310), (916, 310), (916, 344)], PALETTE["red_stroke"], width=4)
    draw_text(draw, 1270, 632, ["重新规划 / 生成"], size=16, color=PALETTE["red_stroke"], bold=True)
    draw_text(draw, 1356, 988, ["停止"], size=16, color=PALETTE["orange_stroke"], bold=True)

    rounded_rect(draw, 426, 800, 250, 176, fill="#ffffff", outline=PALETTE["line"], radius=20)
    draw_text(draw, 448, 820, ["当前重点"], size=18, bold=True)
    draw_text(draw, 448, 860, ["基础设施已经形成闭环：", "知识准备、检索、规划、生成、", "真实 CodeQL 验证与结果落盘。", "当前主要瓶颈是查询精度。"], size=15, color=PALETTE["muted"], spacing=6)
    draw_text(draw, 56, 1082, ["图意：概括当前仓库的工作流程，可直接用于论文、汇报或技术分享。"], size=15, color=PALETTE["muted"])

    image.save(OUTPUT_PNG)


def main() -> None:
    svg = build_svg()
    ET.fromstring(svg)
    OUTPUT_SVG.write_text(svg, encoding="utf-8")
    render_png()
    print(OUTPUT_SVG)


if __name__ == "__main__":
    main()
