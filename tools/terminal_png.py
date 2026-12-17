"""Render the real console output of main.py as a terminal-style PNG.

Runs main.py with the given arguments, records rich's styled output and
draws it character by character on a monospace grid (no fonts guessed by an
SVG renderer, so columns line up exactly).

    python tools/terminal_png.py out.png --bracket high --top 10
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont
from rich.terminal_theme import MONOKAI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def render(out_png, argv, width=None, size=26):
    if width:
        main.console.width = width
    sys.argv = ["main.py"] + argv
    main.main()
    segs = list(main.console._record_buffer)
    theme = MONOKAI
    bg = theme.background_color.rgb if hasattr(theme.background_color, "rgb") \
        else tuple(theme.background_color)
    fg = tuple(theme.foreground_color)
    f, fb = ImageFont.truetype(FONT, size), ImageFont.truetype(FONT_B, size)
    cw = f.getbbox("M")[2]
    lh = int(size * 1.32)
    lines, cur = [], []
    for s in segs:
        parts = s.text.split("\n")
        for k, p in enumerate(parts):
            if k:
                lines.append(cur)
                cur = []
            if p:
                cur.append((p, s.style))
    if cur:
        lines.append(cur)
    while lines and not lines[-1]:
        lines.pop()
    cols = max(sum(len(t) for t, _ in ln) for ln in lines)
    pad, bar = 28, 54
    W, H = pad * 2 + cols * cw, bar + pad + len(lines) * lh
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    for k, c in enumerate([(255, 95, 87), (254, 188, 46), (40, 200, 64)]):
        d.ellipse((pad + k * 34, 18, pad + k * 34 + 20, 38), fill=c)
    title = "$ python main.py " + " ".join(argv)
    d.text((W // 2 - len(title) * cw // 2, 14), title, font=f, fill=(200, 200, 200))
    for r, ln in enumerate(lines):
        x = pad
        y = bar + pad // 2 + r * lh
        for text, style in ln:
            col = fg
            font = f
            if style is not None:
                if style.color is not None:
                    col = tuple(style.color.get_truecolor(theme))
                if style.bold:
                    font = fb
            for ch in text:
                d.text((x, y), ch, font=font, fill=col)
                x += cw
    img.save(out_png)
    print("saved", out_png, img.size)


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2:])
