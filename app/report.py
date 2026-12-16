"""Builds the downloadable PDF prediction report."""
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .disease_info import DISCLAIMER

GREEN = colors.HexColor("#1d6b3a")


def build_report(row, info, image_path):
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Crop disease report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=GREEN, alignment=0, fontSize=22)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=GREEN, spaceBefore=12)
    body = ss["BodyText"]
    small = ParagraphStyle("small", parent=body, fontSize=8, textColor=colors.HexColor("#555555"))

    def bullets(items):
        return ListFlowable([ListItem(Paragraph(escape(i), body)) for i in items], bulletType="bullet", leftIndent=14)

    status = "Healthy" if row["is_healthy"] else "Infected"
    story = [Paragraph("Crop Disease Detection Report", h1)]

    summary = Table(
        [["Crop", row["crop"]], ["Result", row["predicted_disease"]], ["Status", status],
         ["Confidence", f"{row['confidence']:.1f}%"], ["Date", row["created_at"]]],
        colWidths=[3 * cm, 12 * cm],
    )
    summary.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor("#cfe0c9")),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [Spacer(1, 6), summary, Spacer(1, 10)]

    path = Path(image_path)
    if path.exists():
        with PILImage.open(path) as im:
            w, h = im.size
        max_w, max_h = 9 * cm, 7 * cm
        scale = min(max_w / w, max_h / h)
        story += [Image(str(path), width=w * scale, height=h * scale, hAlign="LEFT"), Spacer(1, 6)]

    if info:
        story += [Paragraph("Symptoms", h2), bullets(info["symptoms"]),
                  Paragraph("Causes", h2), Paragraph(escape(info["causes"]), body),
                  Paragraph("Recommended treatment", h2), bullets(info["treatment"]),
                  Paragraph("Preventive measures", h2), bullets(info["prevention"])]
    story += [Spacer(1, 14), Paragraph(escape(DISCLAIMER), small)]
    doc.build(story)
    buf.seek(0)
    return buf
