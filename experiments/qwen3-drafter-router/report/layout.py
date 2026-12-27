"""Small typesetting helpers for the Russian A4 research report. Coordinates run from the top."""
from html import escape
import os
from pathlib import Path
import re
import sys

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

WIDTH, HEIGHT = A4
LEFT, RIGHT = 45, WIDTH-45
BODY = RIGHT-LEFT
INK = "#122e3d"
GREEN = "#006c5b"
BLUE = "#3e6283"
GREY = "#4b6471"
HAIR = "#cdd9d7"
PALE = "#e7f3ef"
RUST = "#a5442c"
LIGHT = "#f4f6f5"
WHITE = "#ffffff"
STD, BOLD, SERIF = "StudySans", "StudyBold", "StudySerif"


def install_fonts():
    base = Path(os.environ.get("PT_FONT_DIR", "/System/Library/Fonts/Supplemental"))
    for name, face, index, separate in [(STD, "PTSans.ttc", 0, "PTSans-Regular.ttf"),
                                        (BOLD, "PTSans.ttc", 7, "PTSans-Bold.ttf"),
                                        (SERIF, "PTSerif.ttc", 0, "PTSerif-Regular.ttf")]:
        if (base / separate).exists():
            face, index = separate, 0
        fonts.registerFont(TTFont(name, str(base / face), subfontIndex=index))
    fonts.registerFontFamily(STD, normal=STD, bold=BOLD, italic=STD, boldItalic=BOLD)


def distance(text, face, size):
    return fonts.stringWidth(text, face, size)


def check_chars(text, face):
    charset = fonts.getFont(face).face.charToGlyph
    missing = {c for c in text if ord(c) not in charset and c not in "\n\t\r"}
    if missing:
        raise ValueError(f"{face} missing {sorted(missing)} in {text!r}")


def num(value, dec=2):
    return f"{value:,.{dec}f}".replace(",", "\u00a0").replace(".", ",").replace("-", "−")


def pct(value, dec=2, sign=True):
    return ("+" if value > 0 and sign else "") + num(value, dec) + "%"


def interval(pair):
    return "от " + pct(pair[0]) + " до " + pct(pair[1])


def connected(text):
    """Keep thousands, measures and short Russian prepositions on the same line."""
    text = re.sub(r"(?<=\d) (?=\d{3}\b)", "\u00a0", text)
    text = re.sub(r"(?<=\d) (?=(?:ГиБ|МиБ|мкс|мс|токена/с|TPS|с)\b)", "\u00a0", text)
    text = re.sub(r"\b(в|к|с|у|и|о|а|на|от|до|за|по|из|не|все|для) (?=\S)", r"\1" + "\u00a0",
                  text, flags=re.I)
    return text


class Paper:
    def __init__(self, path):
        install_fonts()
        self.page = 0
        self.y = 0
        self.c = Canvas(str(path), pagesize=A4, pageCompression=1, invariant=1, lang="ru-RU")
        self.c.setTitle("Выбор словаря DSpark для Qwen3-1.7B")
        self.c.setAuthor("Vladislav Enbaev")
        self.c.setSubject("Проверка скорости и совпадения токенов на Apple M1 Pro")

    def rule(self, y, x1=LEFT, x2=RIGHT, color=HAIR, thick=.55):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(thick)
        self.c.line(x1, HEIGHT-y, x2, HEIGHT-y)

    def rect(self, x, top, width, height, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, HEIGHT-top-height, width, height, stroke=0, fill=1)

    def text(self, x, y, value, size=11.5, face=STD, color=INK, align="left", max_width=None, url=None):
        value = str(value)
        check_chars(value, face)
        width = distance(value, face, size)
        if max_width is not None and width > max_width + .25:
            raise ValueError(f"Page {self.page} text {value!r} needs {width:.1f} pt, available {max_width:.1f}")
        if align == "right":
            x -= width
        if align == "center":
            x -= width / 2
        if x < LEFT-1 or x+width > RIGHT+1:
            raise ValueError(f"Page {self.page} horizontal overflow {value!r}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(face, size)
        self.c.drawString(x, HEIGHT-y, value)
        if url:
            self.c.linkURL(url, (x, HEIGHT-y-2, x+width, HEIGHT-y+size), relative=0, thickness=0)

    def begin(self, topic, title=None):
        self.page += 1
        self.c.bookmarkPage("p" + str(self.page))
        self.c.addOutlineEntry(topic, "p" + str(self.page))
        self.text(LEFT, 35, "QWEN3-1.7B   /   DSpark", 10.1, BOLD, GREEN)
        self.text(RIGHT, 35, topic, 10.4, STD, GREY, "right")
        self.rule(46)
        self.y = 67
        if title:
            self.text(LEFT, self.y+18, title, 23.5, SERIF, max_width=BODY)
            self.y += 39

    def end(self):
        print(f"Page {self.page:02d} body bottom {self.y:.1f} pt", file=sys.stderr)
        if self.y > 787:
            raise ValueError(f"Page {self.page} body exceeds the footer limit by {self.y-787:.1f} pt")
        self.rule(797)
        self.text(LEFT, 814, "Apple M1 Pro   /   Metal   /   Q8_0", 9.1, STD, GREY)
        self.text(RIGHT, 814, f"{self.page:02d}", 10, BOLD, INK, "right")
        self.c.showPage()

    def save(self):
        self.c.save()

    def p(self, text, size=12, lead=16, after=10, color=INK, x=LEFT, width=BODY, bold=False):
        text = connected(text)
        check_chars(text, STD)
        style = ParagraphStyle("body", fontName=BOLD if bold else STD, fontSize=size, leading=lead,
                               textColor=HexColor(color), splitLongWords=False)
        markup = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", escape(text))
        paragraph = Paragraph(markup, style)
        _, height = paragraph.wrap(width, 1200)
        paragraph.drawOn(self.c, x, HEIGHT-self.y-height)
        self.y += height + after

    def h(self, text, before=6):
        self.y += before
        self.text(LEFT, self.y+13, text, 15, BOLD, GREEN, max_width=BODY)
        self.y += 22

    def note(self, text, after=8):
        self.p(text, size=10.4, lead=13.7, after=after, color=GREY)

    def callout(self, text):
        start = self.y
        self.p(text, 12.2, 16.3, after=0, x=LEFT+13, width=BODY-13)
        self.rect(LEFT, start+1, 2.4, self.y-start-2, GREEN)
        self.y += 12

    def table(self, headers, rows, widths, *, align=None, size=11.3, height=22, accents=(),
              headsize=9.6, gap=11, rowcolors=None):
        scale = BODY/sum(widths)
        widths = [v*scale for v in widths]
        align = align or ("l" + "r" * (len(headers)-1))
        assert len(align) == len(headers) == len(widths)
        for i, row in enumerate([headers] + list(rows)):
            assert len(row) == len(headers)
            accent = i-1 in accents
            if i == 0:
                self.rect(LEFT, self.y, BODY, height, LIGHT)
            elif accent:
                self.rect(LEFT, self.y, BODY, height, PALE)
            x = LEFT
            for j, (value, limit, a) in enumerate(zip(row, widths, align)):
                face = BOLD if accent or not i else STD
                use = headsize if i == 0 else size
                colour = (GREY if not i else GREEN if accent else
                          (rowcolors.get(i-1, INK) if rowcolors else INK))
                loc = x+6 if a == "l" else x+limit-6 if a == "r" else x+limit/2
                self.text(loc, self.y+height/2+use*.32, value, use, face, colour,
                          {"l": "left", "c": "center", "r": "right"}[a], max_width=limit-11)
                x += limit
            self.y += height
            self.rule(self.y, thick=.45)
        self.y += gap

    def refs(self, links, gap=12):
        x = LEFT
        for label, url in links:
            width = distance(label, BOLD, 10.2)
            if x+width > RIGHT:
                self.y += 15
                x = LEFT
            self.text(x, self.y+10, label, 10.2, BOLD, BLUE, url=url)
            self.rule(self.y+12, x, x+width, "#a9bdcc", .45)
            x += width+gap
        self.y += 21
