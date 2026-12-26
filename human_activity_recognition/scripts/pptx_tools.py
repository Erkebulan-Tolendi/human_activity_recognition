"""python-pptx helpers: one theme, native text, native tables and native charts."""
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from PIL import Image

NAVY, BLUE, ORANGE, AQUA = (RGBColor.from_string(c) for c in ("0C3566", "257DE0", "F47230", "00B894"))
INK, MUTED, PALE, WHITE = (RGBColor.from_string(c) for c in ("191919", "5A5A5A", "EAF2FC", "FFFFFF"))
FONT = "Calibri"


class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(13.333), Inches(7.5)
        master = self.prs.slide_masters[0]
        for layout in (self.prs.slide_layouts[5], self.prs.slide_layouts[0]):    # title only, title slide
            for ph in list(layout.placeholders):
                if ph.placeholder_format.type in (13, 15, 16):                    # footer, number, date
                    ph._element.getparent().remove(ph._element)
        title = self.prs.slide_layouts[5].placeholders[0]
        title.left, title.top, title.width, title.height = Inches(.6), Inches(.35), Inches(12.1), Inches(.95)
        self.master = master

    # ------------------------------------------------------------------ slides
    def title_slide(self, title, subtitle, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[0])
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = NAVY
        for ph, text, size, top, h in ((s.shapes.title, title, 44, 2.0, 1.9), (s.placeholders[1], subtitle, 20, 4.1, 1.8)):
            ph.left, ph.top, ph.width, ph.height = Inches(.9), Inches(top), Inches(11.5), Inches(h)
            self._write(ph.text_frame, text, size, WHITE, bold=ph is s.shapes.title)
            ph.text_frame.vertical_anchor = MSO_ANCHOR.TOP
        s.notes_slide.notes_text_frame.text = notes
        return s

    def slide(self, title, notes):
        s = self.prs.slides.add_slide(self.prs.slide_layouts[5])
        self._write(s.shapes.title.text_frame, title, 30, NAVY, bold=True)
        s.shapes.title.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        self.text(s, str(len(self.prs.slides)), 12.3, 7.0, .6, .3, 11, MUTED, align=PP_ALIGN.RIGHT)
        s.notes_slide.notes_text_frame.text = notes
        return s

    # ---------------------------------------------------------------- content
    def _write(self, tf, text, size, color, bold=False, align=PP_ALIGN.LEFT, bullet=False, gap=6):
        tf.word_wrap = True
        items = text if isinstance(text, list) else [text]
        for i, item in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment, p.space_after = align, Pt(gap)
            if bullet:
                ppr = p._p.get_or_add_pPr()
                ppr.set("marL", "228600"), ppr.set("indent", "-228600")
                bu = ppr.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}buChar", {"char": "•"})
                ppr.append(bu)
            for k, part in enumerate(item.split("**")):
                if part:
                    r = p.add_run()
                    r.text = part
                    r.font.size, r.font.name, r.font.color.rgb = Pt(size), FONT, color
                    r.font.bold = bold or k % 2 == 1

    def text(self, s, text, x, y, w, h, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT, bullet=False, gap=6):
        b = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        b.text_frame.margin_left = b.text_frame.margin_right = 0
        self._write(b.text_frame, text, size, color, bold, align, bullet, gap)
        return b

    def bullets(self, s, items, x, y, w, h, size=17, gap=9):
        return self.text(s, items, x, y, w, h, size, bullet=True, gap=gap)

    def card(self, s, head, body, x, y, w, h, fill=PALE, color=INK, size=15, head_size=18):
        c = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        c.adjustments[0] = .06
        c.fill.solid()
        c.fill.fore_color.rgb = fill
        c.line.fill.background()
        c.shadow.inherit = False
        tf = c.text_frame
        tf.margin_left = tf.margin_right = Inches(.2)
        tf.margin_top = tf.margin_bottom = Inches(.12)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        self._write(tf, [f"**{head}**"] + ([body] if isinstance(body, str) and body else list(body or [])), size, color, gap=4)
        for r in tf.paragraphs[0].runs:
            r.font.size = Pt(head_size)
        return c

    def arrow(self, s, x, y, w=.35, h=.35):
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        a.fill.solid()
        a.fill.fore_color.rgb = BLUE
        a.line.fill.background()
        a.shadow.inherit = False

    def picture(self, s, path, x, y, w, h, alt):
        """Largest size that fits the box, centred in it."""
        iw, ih = Image.open(path).size
        k = min(w / iw, h / ih)
        pic = s.shapes.add_picture(str(path), Inches(x + (w - iw * k) / 2), Inches(y + (h - ih * k) / 2), Inches(iw * k))
        pic._element.nvPicPr.cNvPr.set("descr", alt)
        return pic

    def table(self, s, header, rows, x, y, widths, row_h=.42, size=14, highlight=()):
        shape = s.shapes.add_table(len(rows) + 1, len(header), Inches(x), Inches(y), Inches(sum(widths)), Inches(row_h * (len(rows) + 1)))
        t = shape.table
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for i, row in enumerate([header] + rows):
            t.rows[i].height = Inches(row_h)
            for j, v in enumerate(row):
                c = t.cell(i, j)
                c.fill.solid()
                c.fill.fore_color.rgb = NAVY if i == 0 else (PALE if (i - 1) in highlight else WHITE)
                c.vertical_anchor = MSO_ANCHOR.MIDDLE
                c.margin_top = c.margin_bottom = Inches(.03)
                self._write(c.text_frame, str(v), size, WHITE if i == 0 else INK, bold=i == 0 or (i - 1) in highlight,
                            align=PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER, gap=0)
        return t

    def bar_chart(self, s, categories, series, x, y, w, h, title, maximum=1.0, fmt="0.00"):
        """Native clustered horizontal bars; ``series`` is {name: values}."""
        data = CategoryChartData()
        data.categories = categories
        for n, v in series.items():
            data.add_series(n, [round(float(i), 4) for i in v])
        chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), data).chart
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        r = chart.chart_title.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name, r.font.color.rgb = Pt(14), True, FONT, INK
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
            chart.legend.font.size, chart.legend.font.name = Pt(12), FONT
        chart.category_axis.reverse_order = True
        chart.category_axis.tick_labels.font.size = Pt(12)
        chart.category_axis.format.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)
        va = chart.value_axis
        va.minimum_scale, va.maximum_scale, va.visible, va.has_major_gridlines = 0, maximum, False, False
        plot = chart.plots[0]
        plot.gap_width, plot.overlap = 55, -5
        plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = fmt, False
        plot.data_labels.font.size, plot.data_labels.position = Pt(12), XL_LABEL_POSITION.OUTSIDE_END
        for ser, c in zip(plot.series, (BLUE, ORANGE, AQUA)):
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = c
        return chart

    def save(self, path):
        self.prs.save(path)
