"""Small python-docx helpers shared by the document builders."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

DARK = RGBColor(0x0C, 0x35, 0x66)


def new_document(margin_cm=2.2, body_pt=11) -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(margin_cm)
    sec.top_margin = sec.bottom_margin = Cm(2)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(body_pt)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.08
    for name, size, before, after in (("Title", 22, 0, 4), ("Heading 1", 15, 14, 4), ("Heading 2", 12, 10, 3)):
        st = doc.styles[name]
        st.font.name, st.font.size, st.font.bold, st.font.color.rgb = "Calibri", Pt(size), True, DARK
        fonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in list(fonts.attrib):
            if "Theme" in a:
                del fonts.attrib[a]
        fonts.set(qn("w:ascii"), "Calibri"), fonts.set(qn("w:hAnsi"), "Calibri")
        st.paragraph_format.space_before, st.paragraph_format.space_after = Pt(before), Pt(after)
        st.paragraph_format.keep_with_next = True
        for border in st.element.xpath(".//w:pBdr"):
            border.getparent().remove(border)
    doc.styles["Caption"].font.size = Pt(9)
    doc.styles["Caption"].font.color.rgb = RGBColor(0x55, 0x55, 0x55)
    doc.styles["Caption"].font.bold = False
    _page_number(sec.footer.paragraphs[0])
    return doc


def _page_number(par):
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        el = OxmlElement("w:fldChar" if kind else "w:instrText")
        if kind:
            el.set(qn("w:fldCharType"), kind)
        else:
            el.text = text
        run._r.append(el)


def para(doc, text, style=None, italic=False):
    """Text with **bold** segments."""
    p = doc.add_paragraph(style=style)
    for i, part in enumerate(text.split("**")):
        r = p.add_run(part)
        r.bold, r.italic = i % 2 == 1 or None, italic or None
    return p


def bullets(doc, items, style="List Bullet"):
    for t in items:
        para(doc, t, style).paragraph_format.space_after = Pt(2)


def table(doc, header, rows, widths_cm, size=9.5, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(header))
    t.style, t.alignment, t.autofit = "Table Grid", WD_TABLE_ALIGNMENT.CENTER, False
    for i, row in enumerate([header] + [list(r) for r in rows]):
        cells = t.rows[0].cells if i == 0 else t.add_row().cells
        for j, (c, v) in enumerate(zip(cells, row)):
            c.width = Cm(widths_cm[j])
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            r.bold = i == 0 or (i - 1) in bold_rows
            p.paragraph_format.keep_with_next = len(rows) <= 12 and i < len(rows)    # keep short tables whole
            sample = str(rows[0][j])
            if sample[:1].isdigit() or sample[:1] in ">≥–+-":
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if i == 0:
                shade = OxmlElement("w:shd")
                shade.set(qn("w:val"), "clear"), shade.set(qn("w:fill"), "E3EDF9")
                c._tc.get_or_add_tcPr().append(shade)
        trpr = t.rows[-1]._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trpr.append(OxmlElement("w:tblHeader"))
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def caption(doc, text, keep_next=False):
    p = doc.add_paragraph(text, style="Caption")
    p.paragraph_format.keep_with_next = keep_next
    return p


def figure(doc, path, text, width_cm=16.4):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    pic = p.add_run().add_picture(str(path), width=Cm(width_cm))
    pic._inline.docPr.set("descr", text)
    caption(doc, text)
