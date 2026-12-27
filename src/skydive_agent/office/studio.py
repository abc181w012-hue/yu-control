from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path
from typing import Any


THEMES: dict[str, dict[str, tuple[int, int, int]]] = {
    "obsidian": {
        "bg": (11, 16, 28),
        "card": (20, 29, 48),
        "border": (45, 65, 102),
        "primary": (56, 189, 248),
        "accent": (129, 140, 248),
        "text": (241, 245, 249),
        "muted": (148, 163, 184),
        "good": (52, 211, 153),
    },
    "executive": {
        "bg": (248, 250, 252),
        "card": (255, 255, 255),
        "border": (203, 213, 225),
        "primary": (15, 76, 129),
        "accent": (2, 132, 199),
        "text": (15, 23, 42),
        "muted": (71, 85, 105),
        "good": (16, 185, 129),
    },
    "editorial": {
        "bg": (250, 248, 245),
        "card": (255, 255, 255),
        "border": (214, 211, 209),
        "primary": (180, 83, 9),
        "accent": (15, 118, 110),
        "text": (28, 25, 23),
        "muted": (87, 83, 78),
        "good": (21, 128, 61),
    },
}


def _default_office_dir() -> Path:
    d = Path.home() / ".yu-control" / "office"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _safe_stem(name: str, fallback: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in ("_", "-", " ")) else "_" for c in name).strip()
    cleaned = cleaned.replace(" ", "_")[:36].strip("_")
    return cleaned or fallback


def _rgb_css(rgb: tuple[int, int, int]) -> str:
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def create_presentation(spec: dict[str, Any], out_path: str | Path | None = None) -> dict[str, Any]:
    """Build a professionally styled 16:9 PowerPoint (.pptx) + interactive HTML deck."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_SHAPE
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    title = str(spec.get("title") or "Presentation").strip()
    subtitle = str(spec.get("subtitle") or "").strip()
    theme_key = str(spec.get("theme") or "obsidian").lower()
    pal = THEMES.get(theme_key, THEMES["obsidian"])
    slides_spec = spec.get("slides") or []
    if not slides_spec:
        raise ValueError("Presentation spec must contain at least one slide")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    def c(key: str) -> RGBColor:
        r, g, b = pal[key]
        return RGBColor(r, g, b)

    def paint_bg(slide) -> None:
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = c("bg")

    def add_header(slide, s_title: str, tag: str, page_idx: int) -> None:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(0.45), Inches(0.12), Inches(0.52))
        bar.fill.solid()
        bar.fill.fore_color.rgb = c("primary")
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(0.9), Inches(0.38), Inches(10.6), Inches(0.68))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = s_title
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.name = "Microsoft YaHei"
        p.font.color.rgb = c("text")

        ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.0), Inches(12.0), Inches(0.35))
        fp = ft.text_frame.paragraphs[0]
        fp.text = f"{title}  |  {tag}  |  {page_idx:02d}"
        fp.font.size = Pt(10)
        fp.font.name = "Microsoft YaHei"
        fp.font.color.rgb = c("muted")

    for idx, s in enumerate(slides_spec, start=1):
        slide = prs.slides.add_slide(blank)
        paint_bg(slide)
        layout = str(s.get("layout") or ("cover" if idx == 1 else "bullets")).lower()
        raw_s_title = str(s.get("title") or "").strip()
        raw_s_sub = str(s.get("subtitle") or "").strip()
        s_title = title if (not raw_s_title or raw_s_title in {"封面标题", "主标题", "标题"}) else raw_s_title
        s_sub = subtitle if (not raw_s_sub or raw_s_sub in {"副标题"}) else raw_s_sub

        if layout == "cover":
            accent = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.15), Inches(1.4), Inches(0.1))
            accent.fill.solid()
            accent.fill.fore_color.rgb = c("primary")
            accent.line.fill.background()

            tb = slide.shapes.add_textbox(Inches(0.85), Inches(2.4), Inches(11.6), Inches(1.8))
            tf = tb.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.text = s_title
            p.font.size = Pt(46)
            p.font.bold = True
            p.font.name = "Microsoft YaHei"
            p.font.color.rgb = c("text")

            if s_sub:
                p2 = tf.add_paragraph()
                p2.space_before = Pt(16)
                p2.text = s_sub
                p2.font.size = Pt(20)
                p2.font.name = "Microsoft YaHei"
                p2.font.color.rgb = c("muted")

            meta = str(s.get("meta") or "yu-control Office Studio")
            mt = slide.shapes.add_textbox(Inches(0.85), Inches(6.45), Inches(11.0), Inches(0.45))
            mp = mt.text_frame.paragraphs[0]
            mp.text = meta
            mp.font.size = Pt(13)
            mp.font.name = "Microsoft YaHei"
            mp.font.color.rgb = c("primary")

        elif layout == "metrics":
            add_header(slide, s_title, "KEY METRICS", idx)
            metrics = s.get("metrics") or []
            count = max(1, min(4, len(metrics)))
            gap = 0.35
            total_w = 12.0
            card_w = (total_w - gap * (count - 1)) / count
            for i, m in enumerate(metrics[:4]):
                left = 0.65 + i * (card_w + gap)
                card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.85), Inches(card_w), Inches(3.85))
                card.fill.solid()
                card.fill.fore_color.rgb = c("card")
                card.line.color.rgb = c("border")
                card.line.width = Pt(1.2)

                tb = slide.shapes.add_textbox(Inches(left + 0.28), Inches(2.15), Inches(card_w - 0.56), Inches(3.25))
                tf = tb.text_frame
                tf.word_wrap = True
                p0 = tf.paragraphs[0]
                p0.text = str(m.get("label") or "")
                p0.font.size = Pt(14)
                p0.font.bold = True
                p0.font.name = "Microsoft YaHei"
                p0.font.color.rgb = c("muted")

                p1 = tf.add_paragraph()
                p1.space_before = Pt(18)
                p1.text = str(m.get("value") or "")
                p1.font.size = Pt(38)
                p1.font.bold = True
                p1.font.name = "Microsoft YaHei"
                p1.font.color.rgb = c("primary") if i % 2 == 0 else c("good")

                p2 = tf.add_paragraph()
                p2.space_before = Pt(14)
                p2.text = str(m.get("detail") or "")
                p2.font.size = Pt(14)
                p2.font.name = "Microsoft YaHei"
                p2.font.color.rgb = c("text")

        elif layout == "two_column":
            add_header(slide, s_title, "COMPARISON", idx)
            left_data = s.get("left") or {}
            right_data = s.get("right") or {}
            for col_i, col in enumerate((left_data, right_data)):
                lx = 0.65 if col_i == 0 else 6.82
                card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx), Inches(1.45), Inches(5.85), Inches(5.1))
                card.fill.solid()
                card.fill.fore_color.rgb = c("card")
                card.line.color.rgb = c("primary") if col_i == 1 else c("border")
                card.line.width = Pt(1.5 if col_i == 1 else 1.0)

                tb = slide.shapes.add_textbox(Inches(lx + 0.35), Inches(1.75), Inches(5.15), Inches(4.5))
                tf = tb.text_frame
                tf.word_wrap = True
                p0 = tf.paragraphs[0]
                p0.text = str(col.get("heading") or ("方案对比" if col_i else "核心痛点"))
                p0.font.size = Pt(20)
                p0.font.bold = True
                p0.font.name = "Microsoft YaHei"
                p0.font.color.rgb = c("primary") if col_i == 1 else c("accent")
                for b in col.get("bullets") or []:
                    pb = tf.add_paragraph()
                    pb.space_before = Pt(12)
                    pb.text = f"•  {b}"
                    pb.font.size = Pt(15)
                    pb.font.name = "Microsoft YaHei"
                    pb.font.color.rgb = c("text")

        elif layout == "timeline":
            add_header(slide, s_title, "ROADMAP", idx)
            steps = s.get("steps") or []
            n = max(1, min(5, len(steps)))
            gap = 0.25
            card_w = (12.0 - gap * (n - 1)) / n
            for i, st in enumerate(steps[:5]):
                lx = 0.65 + i * (card_w + gap)
                badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(lx + card_w * 0.5 - 0.32), Inches(1.55), Inches(0.64), Inches(0.64))
                badge.fill.solid()
                badge.fill.fore_color.rgb = c("primary")
                badge.line.fill.background()
                bt = badge.text_frame
                bp = bt.paragraphs[0]
                bp.text = f"{i + 1:02d}"
                bp.alignment = PP_ALIGN.CENTER
                bp.font.size = Pt(16)
                bp.font.bold = True
                bp.font.color.rgb = c("bg")

                card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(lx), Inches(2.45), Inches(card_w), Inches(3.95))
                card.fill.solid()
                card.fill.fore_color.rgb = c("card")
                card.line.color.rgb = c("border")
                tb = slide.shapes.add_textbox(Inches(lx + 0.2), Inches(2.68), Inches(card_w - 0.4), Inches(3.5))
                tf = tb.text_frame
                tf.word_wrap = True
                p0 = tf.paragraphs[0]
                p0.text = str(st.get("title") or f"阶段 {i + 1}")
                p0.font.size = Pt(16)
                p0.font.bold = True
                p0.font.name = "Microsoft YaHei"
                p0.font.color.rgb = c("text")
                p1 = tf.add_paragraph()
                p1.space_before = Pt(10)
                p1.text = str(st.get("detail") or "")
                p1.font.size = Pt(13)
                p1.font.name = "Microsoft YaHei"
                p1.font.color.rgb = c("muted")

        elif layout == "table":
            add_header(slide, s_title, "DATA TABLE", idx)
            headers = s.get("headers") or []
            rows = s.get("rows") or []
            if headers and rows:
                t_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(0.65), Inches(1.45), Inches(12.0), Inches(4.8))
                table = t_shape.table
                for ci, h_txt in enumerate(headers):
                    cell = table.cell(0, ci)
                    cell.fill.solid()
                    cell.fill.fore_color.rgb = c("primary")
                    p = cell.text_frame.paragraphs[0]
                    p.text = str(h_txt)
                    p.font.size = Pt(14)
                    p.font.bold = True
                    p.font.name = "Microsoft YaHei"
                    p.font.color.rgb = c("bg")
                for ri, row in enumerate(rows):
                    for ci, val in enumerate(row[: len(headers)]):
                        cell = table.cell(ri + 1, ci)
                        cell.fill.solid()
                        cell.fill.fore_color.rgb = c("card") if ri % 2 == 0 else c("bg")
                        p = cell.text_frame.paragraphs[0]
                        p.text = str(val)
                        p.font.size = Pt(13)
                        p.font.name = "Microsoft YaHei"
                        p.font.color.rgb = c("text")
        else:
            add_header(slide, s_title, "INSIGHTS", idx)
            card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(1.45), Inches(12.0), Inches(5.15))
            card.fill.solid()
            card.fill.fore_color.rgb = c("card")
            card.line.color.rgb = c("border")
            tb = slide.shapes.add_textbox(Inches(1.05), Inches(1.75), Inches(11.2), Inches(4.55))
            tf = tb.text_frame
            tf.word_wrap = True
            bullets = s.get("bullets") or []
            for bi, b in enumerate(bullets):
                p = tf.paragraphs[0] if bi == 0 else tf.add_paragraph()
                if bi > 0:
                    p.space_before = Pt(14)
                p.text = f"▸  {b}"
                p.font.size = Pt(18)
                p.font.name = "Microsoft YaHei"
                p.font.color.rgb = c("text")

    target = Path(out_path) if out_path else _default_office_dir() / f"{_safe_stem(title, 'deck')}_{int(time.time())}.pptx"
    target.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(target))

    # Also export a self-contained HTML presentation for instant browser preview
    html_path = target.with_suffix(".html")
    html_slides = []
    for idx, s in enumerate(slides_spec, start=1):
        st = html.escape(str(s.get("title") or title))
        items_html = ""
        if s.get("metrics"):
            cards = "".join(
                f"<div class='card'><div class='muted'>{html.escape(str(m.get('label','')))}</div>"
                f"<div class='kpi'>{html.escape(str(m.get('value','')))}</div>"
                f"<div>{html.escape(str(m.get('detail','')))}</div></div>"
                for m in s["metrics"][:4]
            )
            items_html = f"<div class='grid'>{cards}</div>"
        elif s.get("bullets"):
            li = "".join(f"<li>{html.escape(str(b))}</li>" for b in s["bullets"])
            items_html = f"<ul>{li}</ul>"
        elif s.get("subtitle"):
            items_html = f"<p class='sub'>{html.escape(str(s['subtitle']))}</p>"
        html_slides.append(f"<section class='slide'><h1>{st}</h1>{items_html}<footer>{idx:02d} / {len(slides_spec):02d}</footer></section>")

    html_doc = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
body{{margin:0;background:{_rgb_css(pal['bg'])};color:{_rgb_css(pal['text'])};font-family:'Microsoft YaHei',system-ui,sans-serif;}}
.slide{{min-height:100vh;box-sizing:border-box;padding:64px 80px;display:flex;flex-direction:column;justify-content:center;border-bottom:1px solid {_rgb_css(pal['border'])};}}
h1{{font-size:40px;margin:0 0 28px;color:{_rgb_css(pal['primary'])};}}
.sub{{font-size:22px;color:{_rgb_css(pal['muted'])};}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:20px;}}
.card{{background:{_rgb_css(pal['card'])};border:1px solid {_rgb_css(pal['border'])};border-radius:14px;padding:24px;}}
.kpi{{font-size:36px;font-weight:700;margin:12px 0;color:{_rgb_css(pal['good'])};}}
.muted{{color:{_rgb_css(pal['muted'])};font-size:14px;}}
ul{{font-size:20px;line-height:1.8;}}
footer{{margin-top:auto;padding-top:24px;color:{_rgb_css(pal['muted'])};font-size:13px;}}
</style></head><body>{''.join(html_slides)}</body></html>"""
    html_path.write_text(html_doc, encoding="utf-8")

    return {
        "pptx_path": str(target),
        "html_path": str(html_path),
        "slide_count": len(slides_spec),
        "theme": theme_key,
    }


def create_word_document(spec: dict[str, Any], out_path: str | Path | None = None) -> dict[str, Any]:
    """Build a professionally formatted Word (.docx) + Markdown (.md) report."""
    from docx import Document
    from docx.shared import Pt, RGBColor

    title = str(spec.get("title") or "专业文档").strip()
    summary = str(spec.get("summary") or "").strip()
    sections = spec.get("sections") or []
    if not sections:
        raise ValueError("Word document spec must contain sections")

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(11)

    h = doc.add_heading(title, level=0)
    if h.runs:
        h.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    md_lines = [f"# {title}", ""]
    if summary:
        p_sum = doc.add_paragraph()
        r_lbl = p_sum.add_run("核心摘要：")
        r_lbl.bold = True
        p_sum.add_run(summary)
        md_lines.extend([f"> **核心摘要**：{summary}", ""])

    for sec in sections:
        heading = str(sec.get("heading") or "").strip()
        if heading:
            doc.add_heading(heading, level=1)
            md_lines.extend([f"## {heading}", ""])
        for para in sec.get("paragraphs") or []:
            doc.add_paragraph(str(para))
            md_lines.extend([str(para), ""])
        for bullet in sec.get("bullets") or []:
            doc.add_paragraph(str(bullet), style="List Bullet")
            md_lines.append(f"- {bullet}")
        if sec.get("bullets"):
            md_lines.append("")
        tbl = sec.get("table")
        if isinstance(tbl, dict) and tbl.get("headers") and tbl.get("rows"):
            headers = [str(x) for x in tbl["headers"]]
            rows = tbl["rows"]
            w_tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
            w_tbl.style = "Light Grid Accent 1"
            for ci, h_txt in enumerate(headers):
                w_tbl.rows[0].cells[ci].text = h_txt
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row[: len(headers)]):
                    w_tbl.rows[ri + 1].cells[ci].text = str(val)
            md_lines.append("| " + " | ".join(headers) + " |")
            md_lines.append("| " + " | ".join("---" for _ in headers) + " |")
            for row in rows:
                md_lines.append("| " + " | ".join(str(v) for v in row[: len(headers)]) + " |")
            md_lines.append("")

    target = Path(out_path) if out_path else _default_office_dir() / f"{_safe_stem(title, 'report')}_{int(time.time())}.docx"
    target.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(target))
    md_path = target.with_suffix(".md")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "docx_path": str(target),
        "md_path": str(md_path),
        "section_count": len(sections),
    }


def create_excel_workbook(spec: dict[str, Any], out_path: str | Path | None = None) -> dict[str, Any]:
    """Build a styled Excel (.xlsx) workbook with formulas, frozen headers, auto-widths, and embedded charts."""
    from openpyxl import Workbook
    from openpyxl.chart import BarChart, Reference
    from openpyxl.styles import Alignment, Font, PatternFill

    title = str(spec.get("title") or "数据报表").strip()
    sheets = spec.get("sheets") or []
    if not sheets:
        raise ValueError("Excel spec must contain at least one sheet")

    wb = Workbook()
    wb.remove(wb.active)

    header_fill = PatternFill("solid", fgColor="0F4C81")
    header_font = Font(name="Microsoft YaHei", size=11, bold=True, color="FFFFFF")
    zebra_fill = PatternFill("solid", fgColor="F1F5F9")
    body_font = Font(name="Microsoft YaHei", size=10, color="0F172A")

    from openpyxl.utils import get_column_letter

    def _sanitize_formula(val: Any, row_idx: int, col_idx: int, is_total_row: bool = False) -> Any:
        if not isinstance(val, str) or not val.strip().startswith("="):
            return val
        col_let = get_column_letter(col_idx)
        prev_let = get_column_letter(max(1, col_idx - 1))
        raw_f = val.strip()
        # Recover from non-ASCII hallucinated cell refs like =SUM(指挥端:C5)
        if not raw_f.isascii():
            if is_total_row and row_idx > 2:
                return f"=SUM({col_let}2:{col_let}{row_idx - 1})"
            return f"=SUM(B{row_idx}:{prev_let}{row_idx})"
        # Prevent self-referencing circular range like H2 -> =SUM(B2:H2)
        fixed = re.sub(
            rf"(?i)(:[A-Z]*){col_let}{row_idx}\b",
            f":{prev_let}{row_idx}",
            raw_f,
        )
        return fixed

    total_font = Font(name="Microsoft YaHei", size=10, bold=True, color="0F172A")
    total_fill = PatternFill("solid", fgColor="DBEAFE")

    for sh in sheets:
        ws = wb.create_sheet(title=str(sh.get("name") or "Sheet1")[:31])
        headers = sh.get("headers") or []
        rows = [list(r) for r in (sh.get("rows") or [])]
        ws.append(headers)
        for ci in range(1, len(headers) + 1):
            cell = ws.cell(row=1, column=ci)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.freeze_panes = "A2"

        # Auto-append a native SUM total row if missing and numeric rows >= 2
        if len(rows) >= 2 and len(headers) >= 2:
            last_label = str(rows[-1][0] if rows[-1] else "").strip().lower()
            if not any(k in last_label for k in ("总计", "合计", "total", "汇总")):
                total_row: list[Any] = ["总计"]
                end_data_row = len(rows) + 1
                for ci in range(2, len(headers) + 1):
                    col_vals = [r[ci - 1] for r in rows if ci - 1 < len(r)]
                    has_num_or_formula = any(
                        isinstance(v, (int, float))
                        or (isinstance(v, str) and v.strip().startswith("="))
                        for v in col_vals
                    )
                    if has_num_or_formula:
                        c_let = get_column_letter(ci)
                        total_row.append(f"=SUM({c_let}2:{c_let}{end_data_row})")
                    else:
                        total_row.append("")
                rows.append(total_row)

        for ri, row in enumerate(rows, start=2):
            is_total = ri == len(rows) + 1 and any(
                k in str(row[0] if row else "").lower() for k in ("总计", "合计", "total")
            )
            clean_row = [_sanitize_formula(v, ri, ci, is_total) for ci, v in enumerate(row, start=1)]
            ws.append(clean_row)
            for ci in range(1, len(headers) + 1):
                cell = ws.cell(row=ri, column=ci)
                if is_total:
                    cell.font = total_font
                    cell.fill = total_fill
                else:
                    cell.font = body_font
                    if ri % 2 == 1:
                        cell.fill = zebra_fill

        # Auto-fit column widths
        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=8)
            ws.column_dimensions[col[0].column_letter].width = min(42, max(12, max_len * 1.45 + 3))

        # Optional embedded bar chart
        if sh.get("chart") and len(headers) >= 2 and len(rows) >= 2:
            chart = BarChart()
            chart.title = str(sh.get("chart_title") or sh.get("name") or title)
            chart.style = 10
            data_ref = Reference(ws, min_col=2, min_row=1, max_col=len(headers), max_row=len(rows) + 1)
            cats_ref = Reference(ws, min_col=1, min_row=2, max_row=len(rows) + 1)
            chart.add_data(data_ref, titles_from_data=True)
            chart.set_categories(cats_ref)
            chart.width = 16
            chart.height = 9
            ws.add_chart(chart, f"A{len(rows) + 4}")

    target = Path(out_path) if out_path else _default_office_dir() / f"{_safe_stem(title, 'workbook')}_{int(time.time())}.xlsx"
    target.parent.mkdir(parents=True, exist_ok=True)
    wb.save(str(target))
    return {
        "xlsx_path": str(target),
        "sheet_count": len(sheets),
    }


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python -m skydive_agent.office.studio <ppt|doc|excel> [out_path]")
    kind = sys.argv[1].strip().lower()
    out_path = sys.argv[2] if len(sys.argv) >= 3 and sys.argv[2].strip() else None
    spec = json.loads(sys.stdin.read())
    if kind == "ppt":
        res = create_presentation(spec, out_path)
    elif kind == "doc":
        res = create_word_document(spec, out_path)
    elif kind == "excel":
        res = create_excel_workbook(spec, out_path)
    else:
        raise SystemExit(f"Unknown office kind: {kind}")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
