"""Offline printable A3 landscape PDF architectural presentation sheet using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import Table, TableStyle

from archagent.schemas import ComplianceReport, CriticResult, FloorPlanLayout


def render_blueprint_pdf(
    layout: FloorPlanLayout,
    png_bytes: bytes,
    *,
    floor_pngs: list[tuple[int, bytes]] | None = None,
    compliance: ComplianceReport | None = None,
    critic: CriticResult | None = None,
    prompt_summary: str = "",
) -> bytes:
    """Build a crisp A3 landscape architectural presentation sheet (1 page per floor)."""
    buf = io.BytesIO()
    page_w, page_h = landscape(A3)  # 420 x 297 mm
    c = canvas.Canvas(buf, pagesize=(page_w, page_h))

    pages = floor_pngs if floor_pngs else [(0, png_bytes)]
    for page_floor, page_png in pages:
        _draw_pdf_floor_page(
            c,
            page_w,
            page_h,
            layout,
            page_png,
            floor_idx=page_floor,
            compliance=compliance,
            critic=critic,
            prompt_summary=prompt_summary,
        )
        c.showPage()
    c.save()
    return buf.getvalue()


def _draw_pdf_floor_page(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    layout: FloorPlanLayout,
    png_bytes: bytes,
    *,
    floor_idx: int = 0,
    compliance: ComplianceReport | None = None,
    critic: CriticResult | None = None,
    prompt_summary: str = "",
) -> None:
    floor_label = "Single Floor" if layout.floors == 1 else ("Ground Floor (G)" if floor_idx == 0 else f"Floor {floor_idx} ({floor_idx}F)")
    page_rooms = [r for r in layout.rooms if r.floor == floor_idx] or list(layout.rooms)

    margin = 10 * mm
    panel_w = 112 * mm
    content_w = page_w - 2 * margin
    content_h = page_h - 2 * margin
    split_x = page_w - margin - panel_w

    # Outer architectural frame & vertical divider
    c.setStrokeColor(colors.HexColor("#1e293b"))
    c.setLineWidth(1.4)
    c.rect(margin, margin, content_w, content_h)
    c.setLineWidth(0.9)
    c.line(split_x, margin, split_x, page_h - margin)

    # Header bar over blueprint area
    header_h = 14 * mm
    c.setFillColor(colors.HexColor("#f1f5f9"))
    c.rect(margin, page_h - margin - header_h, split_x - margin, header_h, stroke=1, fill=1)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(margin + 5 * mm, page_h - margin - 6.8 * mm, f"ArchAgent — Architectural Floor Plan Sheet ({floor_label})")
    c.setFont("Helvetica", 8.5)
    c.setFillColor(colors.HexColor("#475569"))
    c.drawString(
        margin + 5 * mm,
        page_h - margin - 11.4 * mm,
        (
            f"Plot {layout.plot_width_ft:.1f}' x {layout.plot_length_ft:.1f}' "
            f"({layout.plot_width_ft * layout.plot_length_ft:.0f} sq.ft)  |  "
            f"{layout.facing}-Facing  |  Ceiling {layout.ceiling_height_ft:.1f} ft  |  "
            f"Solver: {layout.solver_name}"
        ),
    )

    # Left panel: crisp blueprint PNG fitted with aspect ratio preserved
    img_pad = 4 * mm
    avail_w = (split_x - margin) - 2 * img_pad
    avail_h = (content_h - header_h) - 2 * img_pad
    pil_img = Image.open(io.BytesIO(png_bytes))
    iw, ih = pil_img.size
    scale = min(avail_w / max(iw, 1), avail_h / max(ih, 1))
    draw_w, draw_h = iw * scale, ih * scale
    img_x = margin + img_pad + (avail_w - draw_w) / 2.0
    img_y = margin + img_pad + (avail_h - draw_h) / 2.0
    c.drawInlineImage(pil_img, img_x, img_y, width=draw_w, height=draw_h)

    # Right panel cursor (top -> bottom)
    rx = split_x + 4 * mm
    rw = panel_w - 8 * mm
    cursor_y = page_h - margin - 7 * mm

    # Status / Critic Banner
    badge_color = "#15803d" if (critic and critic.passed) else "#b91c1c"
    badge_label = (
        f"VALIDATED • {critic.score:.0f}/100 ({critic.hard_errors} err, {critic.warnings} warn)"
        if critic
        else "DRAFT LAYOUT"
    )
    c.setFillColor(colors.HexColor(badge_color))
    c.roundRect(rx, cursor_y - 6 * mm, rw, 8.5 * mm, 1.8 * mm, stroke=0, fill=1)
    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 9)
    c.drawCentredString(rx + rw / 2.0, cursor_y - 3.0 * mm, badge_label)
    cursor_y -= 13 * mm

    # Room Area Schedule table
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(rx, cursor_y, "ROOM AREA SCHEDULE")
    cursor_y -= 2.5 * mm

    rows = [["Room", "Dims (ft)", "Area"]]
    total_area = 0.0
    for r in page_rooms:
        tag = f"{r.name}*" if r.is_circulation else r.name
        rows.append([tag[:24], f"{r.width:.1f} x {r.height:.1f}", f"{r.area_sqft:.0f} sf"])
        total_area += r.area_sqft
    rows.append(["Total Enclosed", "", f"{total_area:.0f} sf"])

    tbl = Table(rows, colWidths=[rw * 0.50, rw * 0.28, rw * 0.22])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                ("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#e2e8f0")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
            ]
        )
    )
    _tw, th = tbl.wrapOn(c, rw, 150 * mm)
    tbl.drawOn(c, rx, cursor_y - th)
    cursor_y -= th + 6 * mm

    # Compliance & Setbacks Summary
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(rx, cursor_y, "SETBACKS & COMPLIANCE")
    cursor_y -= 4.2 * mm
    sb = layout.setbacks
    bb = layout.buildable
    c.setFont("Helvetica", 7.8)
    c.setFillColor(colors.HexColor("#334155"))
    info_lines = [
        f"Front: {sb.front_ft:.1f}'   Rear: {sb.rear_ft:.1f}'   Left: {sb.left_ft:.1f}'   Right: {sb.right_ft:.1f}'",
        f"Buildable Box: {bb.width:.1f}' x {bb.height:.1f}' ({bb.area_sqft:.0f} sq.ft)",
        f"Enclosed Footprint: {layout.active_envelope.width:.1f}' x {layout.active_envelope.height:.1f}' ({layout.active_envelope.area_sqft:.0f} sq.ft)",
    ]
    if compliance is not None:
        info_lines.append(f"Coverage: {compliance.ground_coverage_pct:.1f}%   |   FAR: {compliance.estimated_far:.2f}")
        if compliance.zoning_template_name:
            info_lines.append(f"Template: {compliance.zoning_template_name[:42]}")
    for line in info_lines:
        c.drawString(rx, cursor_y, line)
        cursor_y -= 3.9 * mm

    if compliance is not None and compliance.compliance_flags:
        cursor_y -= 1.0 * mm
        c.setFont("Helvetica-Oblique", 6.8)
        c.setFillColor(colors.HexColor("#92400e"))
        for flag in compliance.compliance_flags[:3]:
            c.drawString(rx, cursor_y, f"• {flag[:68]}")
            cursor_y -= 3.2 * mm

    # Indicative INR Cost Summary
    if compliance is not None:
        cursor_y -= 3.5 * mm
        cost = compliance.cost
        c.setFillColor(colors.HexColor("#0f172a"))
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(rx, cursor_y, f"INDICATIVE COST ({cost.finish_tier.upper()})")
        cursor_y -= 4.5 * mm
        c.setFillColor(colors.HexColor("#0f766e"))
        c.setFont("Helvetica-Bold", 11)
        c.drawString(rx, cursor_y, f"INR {cost.total_low_inr / 1e5:.1f}L – {cost.total_high_inr / 1e5:.1f}L")
        cursor_y -= 3.8 * mm
        c.setFillColor(colors.HexColor("#475569"))
        c.setFont("Helvetica", 7.4)
        c.drawString(
            rx,
            cursor_y,
            f"Midpoint: INR {cost.midpoint_inr / 1e5:.1f}L ({cost.rate_low_inr_per_sqft:.0f}–{cost.rate_high_inr_per_sqft:.0f}/sq.ft)",
        )
        cursor_y -= 5 * mm

    # Title Block anchored at bottom of right panel
    tb_h = 30 * mm
    tb_y = margin + 4 * mm
    c.setStrokeColor(colors.HexColor("#1e293b"))
    c.setFillColor(colors.HexColor("#f8fafc"))
    c.rect(rx, tb_y, rw, tb_h, stroke=1, fill=1)
    c.setFillColor(colors.HexColor("#0f172a"))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(rx + 3 * mm, tb_y + tb_h - 5 * mm, "PROJECT: ArchAgent Single-Floor Residence")
    c.setFont("Helvetica", 7.2)
    c.setFillColor(colors.HexColor("#334155"))
    if prompt_summary:
        c.drawString(rx + 3 * mm, tb_y + tb_h - 10 * mm, f"Brief: {prompt_summary[:52]}")
    c.drawString(rx + 3 * mm, tb_y + tb_h - 15 * mm, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  Scale: NTS (feet)")
    c.drawString(rx + 3 * mm, tb_y + tb_h - 20 * mm, "* Circulation space inserted for 1-entry door rule")
    c.setFont("Helvetica-Oblique", 6.5)
    c.setFillColor(colors.HexColor("#64748b"))
    c.drawString(rx + 3 * mm, tb_y + 3 * mm, "Indicative concept plan — verify with licensed architect & municipal authority.")
