"""Professional PDF (ReportLab) and CSV report generator for NEXORA."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import APP_NAME, HACKATHON_NAME, LOGO_PATH, PROBLEM_STATEMENT


NAVY = colors.HexColor("#142B55")
CYAN = colors.HexColor("#00B8D9")
LIGHT_BG = colors.HexColor("#F4F7FB")
HEADER_BLUE = colors.HexColor("#1E4C87")
BORDER_GRAY = colors.HexColor("#D6E0EE")
TEXT_DARK = colors.HexColor("#1C2940")
MUTED = colors.HexColor("#5E6E87")


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Export any DataFrame to UTF-8 CSV bytes."""
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def _format_cell(val: Any, max_len: int = 38) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "N/A"
    if isinstance(val, float):
        return f"{val:,.2f}"
    txt = str(val).replace("\n", " ").strip()
    return txt[: max_len - 1] + "…" if len(txt) > max_len else txt


def build_pdf_report(
    title: str,
    summary_items: list[tuple[str, str]],
    df: pd.DataFrame | None = None,
    columns: list[str] | None = None,
    max_rows: int = 60,
    disclaimer: str | None = None,
) -> bytes:
    """Generate a branded NEXORA landscape A4 PDF report."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=landscape(A4),
        leftMargin=1.4 * cm,
        rightMargin=1.4 * cm,
        topMargin=1.3 * cm,
        bottomMargin=1.3 * cm,
        title=f"{APP_NAME} - {title}",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "NexoraTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceAfter=2,
    )
    sub_style = ParagraphStyle(
        "NexoraSub",
        parent=styles["Normal"],
        fontSize=9,
        textColor=MUTED,
        spaceAfter=6,
    )
    section_style = ParagraphStyle(
        "NexoraSec",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=HEADER_BLUE,
        spaceBefore=10,
        spaceAfter=5,
    )
    note_style = ParagraphStyle(
        "NexoraNote",
        parent=styles["Normal"],
        fontSize=8,
        textColor=MUTED,
        spaceBefore=8,
    )

    story: list[Any] = []

    # Header banner with optional logo
    logo_cell: Any = ""
    if LOGO_PATH.exists():
        try:
            logo_cell = Image(str(LOGO_PATH), width=1.6 * cm, height=1.6 * cm)
        except Exception:
            logo_cell = ""

    gen_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    header_text = [
        Paragraph(f"<b>{xml_escape(APP_NAME)}</b> — {xml_escape(title)}", title_style),
        Paragraph(
            f"{xml_escape(HACKATHON_NAME)}  |  {xml_escape(PROBLEM_STATEMENT)}  |  Generated: {gen_ts}",
            sub_style,
        ),
    ]
    header_tbl = Table([[logo_cell, header_text]], colWidths=[2.0 * cm, 24.5 * cm])
    header_tbl.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LINEBELOW", (0, 0), (-1, -1), 2, CYAN),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(header_tbl)
    story.append(Spacer(1, 10))

    # Executive Summary KPI grid
    if summary_items:
        story.append(Paragraph("Executive Summary", section_style))
        kpi_rows = []
        row_buf = []
        for idx, (lbl, val) in enumerate(summary_items):
            cell_html = (
                f"<font size='7.5' color='#5E6E87'>{xml_escape(str(lbl)).upper()}</font>"
                f"<br/><font size='11' color='#142B55'><b>{xml_escape(str(val))}</b></font>"
            )
            row_buf.append(Paragraph(cell_html, styles["Normal"]))
            if len(row_buf) == 4 or idx == len(summary_items) - 1:
                while len(row_buf) < 4:
                    row_buf.append("")
                kpi_rows.append(row_buf)
                row_buf = []
        kpi_tbl = Table(kpi_rows, colWidths=[6.625 * cm] * 4)
        kpi_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
                    ("BOX", (0, 0), (-1, -1), 0.75, BORDER_GRAY),
                    ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(kpi_tbl)
        story.append(Spacer(1, 10))

    # Detailed table
    if df is not None and not df.empty:
        cols = [c for c in (columns or list(df.columns)) if c in df.columns][:10]
        show_df = df[cols].head(max_rows)
        story.append(
            Paragraph(
                f"Detailed Records (Showing {len(show_df)} of {len(df):,})",
                section_style,
            )
        )
        headers = [c.replace("_", " ").title()[:28] for c in cols]
        data = [headers]
        for _, r in show_df.iterrows():
            data.append([_format_cell(r[c], max_len=32) for c in cols])

        col_w = (26.5 * cm) / max(len(cols), 1)
        tbl = Table(data, colWidths=[col_w] * len(cols), repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, 0), 7.5),
                    ("FONTSIZE", (0, 1), (-1, -1), 7.0),
                    ("TEXTCOLOR", (0, 1), (-1, -1), TEXT_DARK),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                    ("GRID", (0, 0), (-1, -1), 0.35, BORDER_GRAY),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        story.append(tbl)
    else:
        story.append(Paragraph("No tabular records available for this report section.", styles["Normal"]))

    story.append(Spacer(1, 10))
    footer_note = disclaimer or (
        "Governance Notice: AI anomaly scores and risk rankings are decision-support investigation signals, "
        "not proof of electricity theft. Any enforcement action requires authorized human verification."
    )
    story.append(Paragraph(footer_note, note_style))

    doc.build(story)
    return buf.getvalue()
