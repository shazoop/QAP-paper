"""Set the appendix plot font for scalable PDF text."""
import logging
import os
from pathlib import Path
import shutil
import subprocess

import matplotlib as mpl
from matplotlib import font_manager


def plot_font(tmp):
    """Keep Latin Modern Roman, converting the outlines for PDF TrueType embedding."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont

    # Matplotlib's bundled CM fonts have pre-1970 metadata.
    logging.getLogger("fontTools.ttLib.tables._h_e_a_d").addFilter(
        lambda record: "timestamp seems very low" not in record.getMessage())
    source = os.environ.get("LM_ROMAN")
    if not source and "QAP_FONT_DIR" in os.environ:
        source = Path(os.environ["QAP_FONT_DIR"]) / "lmroman10-regular.otf"
    if not source and shutil.which("kpsewhich"):
        source = subprocess.run(["kpsewhich", "lmroman10-regular.otf"], text=True,
                                capture_output=True).stdout.strip()
    if not source:
        mpl.rcParams.update({"font.family": "DejaVu Serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})
        return
    font = TTFont(source, recalcTimestamp=False)
    # Matplotlib's Type 42 mode expects glyf outlines. CFF in a FontFile2
    # stream can disappear in some PDF readers even when local previews work.
    glyphs = {}
    for name, glyph in font.getGlyphSet().items():
        pen = TTGlyphPen(None)
        glyph.draw(Cu2QuPen(pen, max_err=.5, reverse_direction=True))
        glyphs[name] = pen.glyph()
    del font["CFF "]
    font.sfntVersion = "\x00\x01\x00\x00"
    fb = FontBuilder(font=font)
    fb.isTTF = True
    fb.setupGlyf(glyphs)
    fb.setupMaxp()
    # Give the temporary derivative its own family name to avoid collisions.
    for rec in font["name"].names:
        if rec.nameID in (1, 4, 6, 16):
            rec.string = "LMRoman10-Quadratic".encode(rec.getEncoding())
    path = tmp / "LMRoman10-Quadratic.ttf"
    font.save(path)
    font_manager.fontManager.addfont(path)
    family = font_manager.FontProperties(fname=path).get_name()
    mpl.rcParams.update({"font.family": family, "mathtext.fontset": "cm", "pdf.fonttype": 42,
                         "pdf.use14corefonts": False, "text.usetex": False})
