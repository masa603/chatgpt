"""Indent report prose in Word while keeping captions, code and table cells aligned."""

import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


def check_numbered_tables(markdown):
    """Reject a report containing an untitled table or inconsistent table numbers."""
    pattern = r'(?m)^\|[^\n]*\n\|[ :|\-]+\n(?:\|[^\n]*(?:\n|$))+'
    tables = []
    for match in re.finditer(pattern, markdown):
        preceding_line = markdown[:match.start()].rstrip().splitlines()[-1]
        caption = re.fullmatch(r'表(\d+)　(.+)', preceding_line)
        assert caption, f'Table without a numbered caption: {match[0].splitlines()[0]}'
        tables.append({'number': int(caption[1]), 'caption': caption[2],
                       'header': match[0].splitlines()[0]})
    assert [table['number'] for table in tables] == list(range(1, len(tables) + 1))
    captions = re.findall(r'(?m)^表\d+　.+$', markdown)
    assert len(captions) == len(tables)
    references = re.findall(r'表\d+(?:[・〜～](?:表)?\d+)*', markdown)
    assert all(1 <= int(n) <= len(tables) for ref in references for n in re.findall(r'\d+', ref))
    return tables


def finish_paragraph_indents(path):
    document = Document(path)
    prose_styles = {'Normal', 'Body Text', 'First Paragraph'}
    for name in ['Body Text', 'First Paragraph']:
        if name in document.styles:
            document.styles[name].paragraph_format.first_line_indent = Pt(10)
    if 'Compact' in document.styles:
        document.styles['Compact'].paragraph_format.first_line_indent = Pt(0)
    count = 0
    for paragraph in document.paragraphs:
        if not paragraph.text.strip() or paragraph.style.name not in prose_styles:
            continue
        if paragraph.alignment == WD_ALIGN_PARAGRAPH.CENTER:
            continue
        properties = paragraph._p.pPr
        if properties is not None and properties.numPr is not None:
            continue
        paragraph.paragraph_format.first_line_indent = Pt(10)
        count += 1
    cells = 0
    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.first_line_indent = Pt(0)
                    cells += 1
    for section in document.sections:
        for part in [section.header, section.footer]:
            for paragraph in part.paragraphs:
                paragraph.paragraph_format.first_line_indent = Pt(0)
    document.save(path)
    return {'first_line_indent_pt': 10, 'prose_paragraphs_indented': count,
            'table_cell_paragraphs_with_zero_indent': cells,
            'captions_and_cover_keep_center_alignment': True}
