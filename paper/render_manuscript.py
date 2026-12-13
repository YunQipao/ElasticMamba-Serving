"""Render the Markdown author-review manuscript; no venue-format claim.

Requires reportlab and a directory containing the DejaVu TTF family.
Run from any directory with --font-dir and --output; source links remain live.
"""
import argparse
import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, TableStyle,
)


def inline(text):
    text = text.replace('\u2011', '-').replace('\u2013', '-').replace('\u2014', '-').replace('\u2212', '-')
    text = html.escape(text)
    text = re.sub(r'`([^`]+)`', r'<font name="Code">\1</font>', text)
    text = re.sub(r'\*\*([^*]+)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'(?<!\*)\*([^*]+)\*', r'<i>\1</i>', text)
    def link(match):
        label, target = match.groups()
        # Relative source paths are printed as labels, not private file URLs.
        return f'<link href="{target}" color="#17527b">{label}</link>' if target.startswith('https://') else label
    return re.sub(r'\[([^\]]+)\]\(([^)]+)\)', link, text)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font-dir', type=Path, required=True)
    p.add_argument('--source', type=Path, default=Path(__file__).with_name('main.md'))
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    for name, file in [('Body', 'DejaVuSerif.ttf'), ('Body-Bold', 'DejaVuSerif-Bold.ttf'),
                       ('Body-Italic', 'DejaVuSerif-Italic.ttf'), ('Body-BoldItalic', 'DejaVuSerif-BoldItalic.ttf'),
                       ('Code', 'DejaVuSansMono.ttf')]:
        pdfmetrics.registerFont(TTFont(name, str(a.font_dir / file)))
    pdfmetrics.registerFontFamily('Body', normal='Body', bold='Body-Bold', italic='Body-Italic', boldItalic='Body-BoldItalic')
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle('Text', fontName='Body', fontSize=9.3, leading=13.3, spaceAfter=7, splitLongWords=True))
    styles.add(ParagraphStyle('TitleReview', parent=styles['Text'], fontName='Body-Bold', fontSize=17, leading=22, spaceAfter=14))
    styles.add(ParagraphStyle('SectionReview', parent=styles['Text'], fontName='Body-Bold', fontSize=12, leading=16, spaceBefore=13, spaceAfter=7, keepWithNext=True))
    styles.add(ParagraphStyle('SubsectionReview', parent=styles['Text'], fontName='Body-Bold', fontSize=10, leading=14, spaceBefore=9, spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle('CellReview', parent=styles['Text'], fontSize=7.3, leading=10.3, spaceAfter=0))
    styles.add(ParagraphStyle('CaptionReview', parent=styles['Text'], fontSize=8, leading=11, textColor=colors.HexColor('#344955'), spaceAfter=8))
    styles.add(ParagraphStyle('EquationReview', parent=styles['Text'], alignment=TA_CENTER, spaceBefore=8, spaceAfter=12))
    width, height = A4
    content_width = width - 102
    story, lines = [], a.source.read_text().splitlines()
    figure = 0

    def paragraph(text, style='Text'):
        return Paragraph(inline(text), styles[style])

    def append_table(rows):
        cells = [r.strip().strip('|').split('|') for r in rows]
        cells = [[c.strip() for c in row] for row in cells if not all(re.fullmatch(r'[-: ]+', c.strip()) for c in row)]
        count = len(cells[0])
        first = .30 if count >= 6 else .37 if count >= 3 else .55
        widths = [content_width * first] + [content_width * (1-first) / (count-1)] * (count-1)
        table = LongTable([[paragraph(c, 'CellReview') for c in row] for row in cells], colWidths=widths, repeatRows=1, hAlign='LEFT')
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e9eff3')),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6), ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ('LINEBELOW', (0, 0), (-1, 0), .6, colors.HexColor('#5e7583')),
            ('LINEBELOW', (0, -1), (-1, -1), .5, colors.HexColor('#9eacb4')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f7f9fa')]),
        ]))
        story.extend([table, Spacer(1, 10)])

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line == r'\[':
            while i < len(lines) and lines[i].strip() != r'\]':
                i += 1
            story.append(Paragraph('S<sub>t</sub> = α<sub>t</sub>S<sub>t-1</sub> + u<sub>t</sub>b<sub>t</sub><super>T</super>,    y<sub>t</sub> = S<sub>t</sub>c<sub>t</sub> + D ⊙ u<sub>t</sub>.', styles['EquationReview']))
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                rows.append(lines[i]); i += 1
            append_table(rows)
            continue
        elif (match := re.fullmatch(r'!\[([^\]]*)\]\(([^)]+)\)', line)):
            figure += 1
            path = a.source.parent / match.group(2)
            image = Image(str(path))
            scale = min(content_width/image.imageWidth, 355/image.imageHeight)
            image.drawWidth = image.imageWidth * scale
            image.drawHeight = image.imageHeight * scale
            caption = paragraph(f'Figure {figure}. {match.group(1)}.', 'CaptionReview')
            story.append(KeepTogether([Spacer(1, 8), image, Spacer(1, 5), caption]))
        elif line.startswith('# '):
            story.append(paragraph(line[2:], 'TitleReview'))
        elif line.startswith('## '):
            if line.startswith('## Appendix A'):
                story.append(PageBreak())
            if line == '## References':
                story.append(PageBreak())
            story.append(paragraph(line[3:], 'SectionReview'))
        elif line.startswith('### '):
            story.append(paragraph(line[4:], 'SubsectionReview'))
        else:
            fragments = [line]
            while i+1 < len(lines) and lines[i+1].strip() and not lines[i+1].startswith(('#', '|', '![', '\\[')):
                i += 1; fragments.append(lines[i].strip())
            story.append(paragraph(' '.join(fragments)))
        i += 1
    # Include the human-readable full bibliography, not merely an external link.
    for line in a.source.with_name('references.md').read_text().splitlines():
        if line.startswith('- '):
            story.append(paragraph(line[2:]))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont('Body', 7)
        canvas.setFillColor(colors.HexColor('#536977'))
        canvas.drawString(51, height-31, 'AUTHOR REVIEW  |  MATCHED-TRAINING EMPIRICAL STUDY')
        canvas.setStrokeColor(colors.HexColor('#cad3d9'))
        canvas.line(51, height-38, width-51, height-38)
        canvas.drawString(51, 27, 'Phase13  -  FP32, endpoint-limited evidence; no submission approval implied')
        canvas.drawRightString(width-51, 27, str(doc.page))
        canvas.restoreState()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(a.output), pagesize=A4, leftMargin=51, rightMargin=51,
                      topMargin=51, bottomMargin=47,
                      title='What Survives State Compression?', author='Author review; authorship pending',
                      subject='Matched-training empirical manuscript, Phase13').build(story, onFirstPage=page, onLaterPages=page)


if __name__ == '__main__':
    main()
