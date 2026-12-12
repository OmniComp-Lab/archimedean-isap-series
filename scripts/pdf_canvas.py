#!/usr/bin/env python3
"""
Standalone PostScript Type-1 vector PDF graphics writer (PDF 1.4)
for Physical Review E figures.

Supports:
  - Vector lines, polylines, polygons, circles, dashed patterns, RGB colors, light fills
  - Built-in Adobe Core-14 Type1 PostScript fonts with exact 1/1000-em AFM glyph width tables:
      /F1 = Times-Roman, /F2 = Times-Italic, /F3 = Times-Bold, /F4 = Symbol, /F5 = Helvetica
  - Scientific Axes helper (ticks, log/linear scales, error bars, markers, legends, math labels)
"""

import math


# Exact Adobe Core-14 Font Metrics (AFM v4.1) character advance widths in 1/1000 em
AFM_WIDTHS_1000 = {
    # /F1 = /Times-Roman
    "F1": {
        " ": 250, "!": 333, '"': 408, "#": 500, "$": 500, "%": 833, "&": 778, "'": 333,
        "(": 333, ")": 333, "*": 500, "+": 564, ",": 250, "-": 333, ".": 250, "/": 278,
        "0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500,
        "8": 500, "9": 500, ":": 278, ";": 278, "<": 564, "=": 564, ">": 564, "?": 444,
        "@": 921, "A": 722, "B": 667, "C": 667, "D": 722, "E": 611, "F": 556, "G": 722,
        "H": 722, "I": 333, "J": 389, "K": 722, "L": 611, "M": 889, "N": 722, "O": 722,
        "P": 556, "Q": 722, "R": 667, "S": 556, "T": 611, "U": 722, "V": 722, "W": 944,
        "X": 722, "Y": 722, "Z": 611, "[": 333, "\\": 278, "]": 333, "^": 469, "_": 500,
        "`": 333, "a": 444, "b": 500, "c": 444, "d": 500, "e": 444, "f": 333, "g": 500,
        "h": 500, "i": 278, "j": 278, "k": 500, "l": 278, "m": 778, "n": 500, "o": 500,
        "p": 500, "q": 500, "r": 333, "s": 389, "t": 278, "u": 500, "v": 500, "w": 722,
        "x": 500, "y": 500, "z": 444, "{": 480, "|": 200, "}": 480, "~": 541,
        "\xb1": 500, "\xd0": 1000,
    },
    # /F2 = /Times-Italic
    "F2": {
        " ": 250, "!": 333, '"': 420, "#": 500, "$": 500, "%": 833, "&": 778, "'": 333,
        "(": 333, ")": 333, "*": 500, "+": 675, ",": 250, "-": 333, ".": 250, "/": 278,
        "0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500,
        "8": 500, "9": 500, ":": 333, ";": 333, "<": 675, "=": 675, ">": 675, "?": 500,
        "@": 920, "A": 611, "B": 611, "C": 667, "D": 722, "E": 611, "F": 611, "G": 722,
        "H": 722, "I": 333, "J": 444, "K": 667, "L": 556, "M": 833, "N": 667, "O": 722,
        "P": 611, "Q": 722, "R": 611, "S": 500, "T": 556, "U": 722, "V": 611, "W": 833,
        "X": 611, "Y": 556, "Z": 556, "[": 389, "\\": 278, "]": 389, "^": 422, "_": 500,
        "`": 333, "a": 500, "b": 500, "c": 444, "d": 500, "e": 444, "f": 278, "g": 500,
        "h": 500, "i": 278, "j": 278, "k": 444, "l": 278, "m": 722, "n": 500, "o": 500,
        "p": 500, "q": 500, "r": 389, "s": 389, "t": 278, "u": 500, "v": 444, "w": 667,
        "x": 444, "y": 444, "z": 389, "{": 400, "|": 275, "}": 400, "~": 541,
        "\xb1": 500, "\xd0": 889,
    },
    # /F3 = /Times-Bold
    "F3": {
        " ": 250, "!": 333, '"': 555, "#": 500, "$": 500, "%": 1000, "&": 833, "'": 333,
        "(": 333, ")": 333, "*": 500, "+": 570, ",": 250, "-": 333, ".": 250, "/": 278,
        "0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500,
        "8": 500, "9": 500, ":": 333, ";": 333, "<": 570, "=": 570, ">": 570, "?": 500,
        "@": 930, "A": 722, "B": 667, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778,
        "H": 778, "I": 389, "J": 500, "K": 778, "L": 667, "M": 944, "N": 722, "O": 778,
        "P": 611, "Q": 778, "R": 722, "S": 556, "T": 667, "U": 722, "V": 722, "W": 1000,
        "X": 722, "Y": 722, "Z": 667, "[": 333, "\\": 278, "]": 333, "^": 581, "_": 500,
        "`": 333, "a": 500, "b": 556, "c": 444, "d": 556, "e": 444, "f": 333, "g": 500,
        "h": 556, "i": 278, "j": 333, "k": 556, "l": 278, "m": 833, "n": 556, "o": 500,
        "p": 556, "q": 556, "r": 444, "s": 389, "t": 333, "u": 556, "v": 500, "w": 722,
        "x": 500, "y": 500, "z": 444, "{": 394, "|": 220, "}": 394, "~": 520,
        "\xb1": 500, "\xd0": 1000,
    },
    # /F4 = /Symbol (SymbolEncoding)
    "F4": {
        " ": 250, "!": 333, '"': 713, "#": 500, "$": 549, "%": 833, "&": 778, "'": 439,
        "(": 333, ")": 333, "*": 500, "+": 549, ",": 250, "-": 549, ".": 250, "/": 278,
        "0": 500, "1": 500, "2": 500, "3": 500, "4": 500, "5": 500, "6": 500, "7": 500,
        "8": 500, "9": 500, ":": 278, ";": 278, "<": 549, "=": 549, ">": 549, "?": 444,
        "@": 549, "A": 722, "B": 667, "C": 722, "D": 612, "E": 611, "F": 763, "G": 603,
        "H": 722, "I": 333, "J": 631, "K": 722, "L": 686, "M": 889, "N": 722, "O": 722,
        "P": 768, "Q": 741, "R": 556, "S": 592, "T": 611, "U": 690, "V": 439, "W": 768,
        "X": 645, "Y": 795, "Z": 611, "[": 333, "\\": 863, "]": 333, "^": 658, "_": 500,
        "`": 500, "a": 631, "b": 549, "c": 549, "d": 494, "e": 439, "f": 521, "g": 411,
        "h": 603, "i": 329, "j": 603, "k": 549, "l": 549, "m": 576, "n": 521, "o": 549,
        "p": 549, "q": 521, "r": 549, "s": 603, "t": 439, "u": 576, "v": 713, "w": 686,
        "x": 493, "y": 686, "z": 494, "{": 480, "|": 200, "}": 480, "~": 549,
        "\xa3": 549, "\xa5": 713, "\xb1": 549, "\xb3": 549, "\xb4": 549, "\xb5": 713,
        "\xb7": 460, "\xb9": 549, "\xba": 549, "\xbb": 549, "\xd7": 250,
        "\xe1": 329,  # angleleft  (\langle)
        "\xf1": 329,  # angleright (\rangle)
    },
    # /F5 = /Helvetica
    "F5": {
        " ": 278, "!": 278, '"': 355, "#": 556, "$": 556, "%": 889, "&": 667, "'": 222,
        "(": 333, ")": 333, "*": 389, "+": 584, ",": 278, "-": 333, ".": 278, "/": 278,
        "0": 556, "1": 556, "2": 556, "3": 556, "4": 556, "5": 556, "6": 556, "7": 556,
        "8": 556, "9": 556, ":": 278, ";": 278, "<": 584, "=": 584, ">": 584, "?": 556,
        "@": 1015, "A": 667, "B": 667, "C": 722, "D": 722, "E": 667, "F": 611, "G": 778,
        "H": 722, "I": 278, "J": 500, "K": 667, "L": 556, "M": 833, "N": 722, "O": 778,
        "P": 667, "Q": 778, "R": 722, "S": 667, "T": 611, "U": 722, "V": 667, "W": 944,
        "X": 667, "Y": 667, "Z": 611, "[": 278, "\\": 278, "]": 278, "^": 469, "_": 556,
        "`": 222, "a": 556, "b": 556, "c": 500, "d": 556, "e": 556, "f": 278, "g": 556,
        "h": 556, "i": 222, "j": 222, "k": 500, "l": 222, "m": 833, "n": 556, "o": 556,
        "p": 556, "q": 556, "r": 333, "s": 500, "t": 278, "u": 556, "v": 500, "w": 722,
        "x": 500, "y": 500, "z": 500, "{": 334, "|": 260, "}": 334, "~": 584,
    },
}


def glyph_width_em(ch: str, font: str = "F1") -> float:
    table = AFM_WIDTHS_1000.get(font, AFM_WIDTHS_1000["F1"])
    return table.get(ch, 500) * 0.001


def string_width_pt(s: str, font: str = "F1", size: float = 9.0) -> float:
    table = AFM_WIDTHS_1000.get(font, AFM_WIDTHS_1000["F1"])
    return sum(table.get(ch, 500) for ch in s) * (0.001 * size)


def _pdf_escape(s: str) -> str:
    out = []
    for ch in s:
        code = ord(ch)
        if ch == "\\":
            out.append("\\\\")
        elif ch == "(":
            out.append("\\(")
        elif ch == ")":
            out.append("\\)")
        elif 32 <= code <= 126:
            out.append(ch)
        else:
            out.append(f"\\{code:03o}")
    return "".join(out)


class PDFCanvas:
    def __init__(self, width_pt: float, height_pt: float):
        self.w = float(width_pt)
        self.h = float(height_pt)
        self.cmds = []

    def save(self):
        self.cmds.append("q")

    def restore(self):
        self.cmds.append("Q")

    def set_stroke_rgb(self, r: float, g: float, b: float):
        self.cmds.append(f"{r:.4f} {g:.4f} {b:.4f} RG")

    def set_fill_rgb(self, r: float, g: float, b: float):
        self.cmds.append(f"{r:.4f} {g:.4f} {b:.4f} rg")

    def set_line_width(self, lw: float):
        self.cmds.append(f"{lw:.3f} w 1 J 1 j")

    def set_dash(self, pattern=None, phase: float = 0.0):
        if not pattern:
            self.cmds.append("[] 0 d")
        else:
            pat_s = " ".join(f"{x:.2f}" for x in pattern)
            self.cmds.append(f"[{pat_s}] {phase:.2f} d")

    def clip_rect(self, x: float, y: float, w: float, h: float):
        self.cmds.append(f"{x:.3f} {y:.3f} {w:.3f} {h:.3f} re W n")

    def line(self, x1: float, y1: float, x2: float, y2: float):
        self.cmds.append(f"{x1:.3f} {y1:.3f} m {x2:.3f} {y2:.3f} l S")

    def polyline(self, pts, close: bool = False, fill: bool = False, stroke: bool = True):
        if len(pts) < 2:
            return
        parts = [f"{pts[0][0]:.3f} {pts[0][1]:.3f} m"]
        for px, py in pts[1:]:
            parts.append(f"{px:.3f} {py:.3f} l")
        if close:
            parts.append("h")
        if fill and stroke:
            parts.append("B")
        elif fill:
            parts.append("f")
        else:
            parts.append("S")
        self.cmds.append(" ".join(parts))

    def rect(self, x: float, y: float, w: float, h: float, fill: bool = False, stroke: bool = True):
        op = "B" if (fill and stroke) else ("f" if fill else "S")
        self.cmds.append(f"{x:.3f} {y:.3f} {w:.3f} {h:.3f} re {op}")

    def circle(self, cx: float, cy: float, r: float, fill: bool = True, stroke: bool = True):
        # 4-segment cubic Bezier approximation to circle (k = 0.55228475)
        k = 0.55228475 * r
        c = [
            f"{cx + r:.3f} {cy:.3f} m",
            f"{cx + r:.3f} {cy + k:.3f} {cx + k:.3f} {cy + r:.3f} {cx:.3f} {cy + r:.3f} c",
            f"{cx - k:.3f} {cy + r:.3f} {cx - r:.3f} {cy + k:.3f} {cx - r:.3f} {cy:.3f} c",
            f"{cx - r:.3f} {cy - k:.3f} {cx - k:.3f} {cy - r:.3f} {cx:.3f} {cy - r:.3f} c",
            f"{cx + k:.3f} {cy - r:.3f} {cx + r:.3f} {cy - k:.3f} {cx + r:.3f} {cy:.3f} c",
            "B" if (fill and stroke) else ("f" if fill else "S"),
        ]
        self.cmds.append(" ".join(c))

    def marker(self, kind: str, cx: float, cy: float, size: float = 2.6, fill: bool = True, stroke: bool = True):
        if kind == "o":
            self.circle(cx, cy, size, fill=fill, stroke=stroke)
        elif kind == "s":
            self.rect(cx - size * 0.88, cy - size * 0.88, size * 1.76, size * 1.76, fill=fill, stroke=stroke)
        elif kind == "^":
            r = size * 1.2
            pts = [
                (cx, cy + r),
                (cx - 0.866 * r, cy - 0.5 * r),
                (cx + 0.866 * r, cy - 0.5 * r),
            ]
            self.polyline(pts, close=True, fill=fill, stroke=stroke)
        elif kind == "d":
            r = size * 1.22
            pts = [(cx, cy + r), (cx - r * 0.82, cy), (cx, cy - r), (cx + r * 0.82, cy)]
            self.polyline(pts, close=True, fill=fill, stroke=stroke)
        elif kind == "v":
            r = size * 1.2
            pts = [
                (cx, cy - r),
                (cx - 0.866 * r, cy + 0.5 * r),
                (cx + 0.866 * r, cy + 0.5 * r),
            ]
            self.polyline(pts, close=True, fill=fill, stroke=stroke)

    def text(self, x: float, y: float, s: str, font: str = "F1", size: float = 9.0,
             align: str = "left", angle_deg: float = 0.0):
        """Draw single-font string s using exact Adobe Core-14 AFM glyph widths."""
        exact_w = string_width_pt(s, font=font, size=size)
        dx = 0.0
        if align == "center":
            dx = -0.5 * exact_w
        elif align == "right":
            dx = -exact_w

        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)
        tx = x + dx * ca
        ty = y + dx * sa
        self.cmds.append(
            f"BT /{font} {size:.2f} Tf {ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {tx:.3f} {ty:.3f} Tm ({_pdf_escape(s)}) Tj ET"
        )

    def rich_text(self, x: float, y: float, spans, size: float = 9.0, align: str = "left", angle_deg: float = 0.0):
        """
        Draw sequence of (font, text_str, rel_scale, dy_rel) spans using exact Adobe Core-14 AFM widths.
        Note in PostScript /Symbol (/F4):
          q -> theta, a -> alpha, b -> beta, n -> nu, f -> phi, m -> mu, D -> Delta,
          \\xe1 -> angleleft (\\langle), \\xf1 -> angleright (\\rangle), - -> minus
        """
        widths = [string_width_pt(txt, font=fnt, size=size * sc) for fnt, txt, sc, _ in spans]
        tot_w = sum(widths)
        cur = 0.0
        if align == "center":
            cur = -0.5 * tot_w
        elif align == "right":
            cur = -tot_w

        rad = math.radians(angle_deg)
        ca, sa = math.cos(rad), math.sin(rad)

        for (fnt, txt, sc, dy_r), w in zip(spans, widths):
            dy = dy_r * size
            tx = x + cur * ca - dy * sa
            ty = y + cur * sa + dy * ca
            s_sz = size * sc
            self.cmds.append(
                f"BT /{fnt} {s_sz:.2f} Tf {ca:.4f} {sa:.4f} {-sa:.4f} {ca:.4f} {tx:.3f} {ty:.3f} Tm ({_pdf_escape(txt)}) Tj ET"
            )
            cur += w

    def write_pdf(self, path: str):
        stream_bytes = ("\n".join(self.cmds) + "\n").encode("latin1")
        objs = []

        # 1: Catalog
        objs.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
        # 2: Pages
        objs.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")
        # 3: Page
        page_str = (
            f"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {self.w:.2f} {self.h:.2f}] "
            f"/Resources << /Font << /F1 4 0 R /F2 5 0 R /F3 6 0 R /F4 7 0 R /F5 8 0 R >> >> "
            f"/Contents 9 0 R >>\nendobj\n"
        )
        objs.append(page_str.encode("latin1"))
        # 4..8: Standard 14 Type1 Fonts
        fonts = [
            (4, "Times-Roman"),
            (5, "Times-Italic"),
            (6, "Times-Bold"),
            (7, "Symbol"),
            (8, "Helvetica"),
        ]
        for oid, fname in fonts:
            objs.append(f"{oid} 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /{fname} >>\nendobj\n".encode("latin1"))
        # 9: Content stream
        objs.append(
            f"9 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("latin1")
            + stream_bytes
            + b"endstream\nendobj\n"
        )

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = [0]
        for ob in objs:
            offsets.append(len(out))
            out.extend(ob)

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n".encode("latin1"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
        out.extend(
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1")
        )
        with open(path, "wb") as f:
            f.write(out)


class PlotBox:
    """Scientific subplot coordinate mapper & axis renderer."""
    def __init__(self, canvas: PDFCanvas, x0: float, y0: float, w: float, h: float,
                 xmin: float, xmax: float, ymin: float, ymax: float):
        self.c = canvas
        self.x0 = x0
        self.y0 = y0
        self.w = w
        self.h = h
        self.xmin = xmin
        self.xmax = xmax
        self.ymin = ymin
        self.ymax = ymax

    def px(self, x: float) -> float:
        return self.x0 + (x - self.xmin) / (self.xmax - self.xmin) * self.w

    def py(self, y: float) -> float:
        return self.y0 + (y - self.ymin) / (self.ymax - self.ymin) * self.h

    def draw_frame_and_ticks(self, xticks, yticks, xfmt="{:.1f}", yfmt="{:.2f}", grid: bool = True):
        c = self.c
        if grid:
            c.save()
            c.set_stroke_rgb(0.88, 0.88, 0.90)
            c.set_line_width(0.4)
            c.set_dash([1.5, 2.0])
            for xt in xticks:
                if self.xmin < xt < self.xmax:
                    xx = self.px(xt)
                    c.line(xx, self.y0, xx, self.y0 + self.h)
            for yt in yticks:
                if self.ymin < yt < self.ymax:
                    yy = self.py(yt)
                    c.line(self.x0, yy, self.x0 + self.w, yy)
            c.restore()

        c.save()
        c.set_stroke_rgb(0.12, 0.12, 0.14)
        c.set_fill_rgb(0.10, 0.10, 0.12)
        c.set_line_width(0.75)
        c.rect(self.x0, self.y0, self.w, self.h, fill=False, stroke=True)

        for xt in xticks:
            if self.xmin - 1e-9 <= xt <= self.xmax + 1e-9:
                xx = self.px(xt)
                c.line(xx, self.y0, xx, self.y0 + 3.2)
                c.line(xx, self.y0 + self.h, xx, self.y0 + self.h - 3.2)
                lbl = xfmt.format(0.0 if abs(xt) < 1e-12 else xt)
                if lbl.startswith("-"):
                    c.rich_text(
                        xx, self.y0 - 10.5,
                        [("F4", "-", 1.0, 0.0), ("F1", lbl[1:], 1.0, 0.0)],
                        size=8.0, align="center",
                    )
                else:
                    c.text(xx, self.y0 - 10.5, lbl, font="F1", size=8.0, align="center")

        for yt in yticks:
            if self.ymin - 1e-9 <= yt <= self.ymax + 1e-9:
                yy = self.py(yt)
                c.line(self.x0, yy, self.x0 + 3.2, yy)
                c.line(self.x0 + self.w, yy, self.x0 + self.w - 3.2, yy)
                lbl = yfmt.format(0.0 if abs(yt) < 1e-12 else yt)
                if lbl.startswith("-"):
                    c.rich_text(
                        self.x0 - 4.2, yy - 2.6,
                        [("F4", "-", 1.0, 0.0), ("F1", lbl[1:], 1.0, 0.0)],
                        size=8.0, align="right",
                    )
                else:
                    c.text(self.x0 - 4.2, yy - 2.6, lbl, font="F1", size=8.0, align="right")
        c.restore()
