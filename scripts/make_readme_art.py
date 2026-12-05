"""Draws the README banner and the speech-to-card diagram, light and dark.

Usage:  python scripts/make_readme_art.py   (writes docs/media/*.svg)
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "media"
FONT = "'Helvetica Neue', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(ground="#eef1f4", grid="#dfe4ea", panel="#ffffff", ink="#14181d", ink2="#47515c",
                  line="#c5cdd6", name="#ffd84d", thing="#f9b46b", doing="#9fd8ac", primary="#14181d",
                  primary_ink="#ffffff"),
    "dark": dict(ground="#12161b", grid="#1b2128", panel="#1c2229", ink="#eef1f4", ink2="#aab4bf",
                 line="#36404b", name="#f2cc45", thing="#f0a85e", doing="#8cc99a", primary="#eef1f4",
                 primary_ink="#12161b"),
}
CARD_INK = "#14181d"


def grid(t, w, h):
    return (f'<defs><pattern id="g" width="32" height="32" patternUnits="userSpaceOnUse">'
            f'<path d="M32 0H0V32" fill="none" stroke="{t["grid"]}" stroke-width="1"/></pattern></defs>'
            f'<rect width="{w}" height="{h}" rx="22" fill="{t["ground"]}"/>'
            f'<rect width="{w}" height="{h}" rx="22" fill="url(#g)"/>')


def banner(t):
    w, h = 1200, 260
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t">
<title id="t">Echo, a word-finding aid built for aphasia. The speaker says "I made some toast in the" and stops; Echo shows the word toaster.</title>
{grid(t, w, h)}
<rect x="56" y="62" width="64" height="64" rx="15" fill="{t["name"]}"/>
<rect x="56" y="118" width="64" height="8" rx="4" fill="{CARD_INK}" fill-opacity=".18"/>
<text x="88" y="107" text-anchor="middle" font-family="{FONT}" font-weight="800" font-size="38" fill="{CARD_INK}">E</text>
<text x="140" y="112" font-family="{FONT}" font-weight="800" font-size="56" fill="{t["ink"]}">Echo</text>
<text x="58" y="170" font-family="{FONT}" font-size="24" fill="{t["ink2"]}">A word-finding aid built for aphasia</text>
<text x="58" y="206" font-family="{FONT}" font-size="20" fill="{t["ink2"]}">echo.liqianyan.com</text>
<text x="640" y="74" font-family="{FONT}" font-size="20" font-weight="700" fill="{t["ink2"]}">The speaker</text>
<text x="770" y="74" font-family="{FONT}" font-size="26" font-weight="700" fill="{t["ink"]}">I made some toast in the …</text>
<rect x="640" y="100" width="500" height="122" rx="20" fill="{t["thing"]}"/>
<rect x="640" y="210" width="500" height="12" rx="6" fill="{CARD_INK}" fill-opacity=".16"/>
<text x="666" y="132" font-family="{FONT}" font-weight="700" font-size="18" fill="{CARD_INK}">Echo’s guess</text>
<text x="664" y="196" font-family="{FONT}" font-weight="800" font-size="62" letter-spacing="-1" fill="{CARD_INK}">toaster</text>
<g transform="translate(940 166)" fill="none" stroke="{CARD_INK}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
<path d="M4 9.5h3.5L12 5.5v13l-4.5-4H4z"/><path d="M15.5 9a4 4 0 0 1 0 6"/><path d="M18 6.5a7.5 7.5 0 0 1 0 11"/></g>
<text x="970" y="186" font-family="{FONT}" font-weight="700" font-size="18" fill="{CARD_INK}">Tap to hear it</text>
</svg>
'''


def box(t, x, y, w, h, title, lines, where, fill=None, ink=None):
    fill = fill or t["panel"]
    ink = ink or t["ink"]
    sub = t["ink2"] if fill == t["panel"] else (ink if fill == t["primary"] else CARD_INK)
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="{fill}" stroke="{t["line"]}" stroke-width="2"/>',
           f'<text x="{x+18}" y="{y+30}" font-family="{FONT}" font-size="15" font-weight="700" letter-spacing=".5" fill="{sub}">{where}</text>',
           f'<text x="{x+18}" y="{y+58}" font-family="{FONT}" font-size="22" font-weight="800" fill="{ink}">{title}</text>']
    for i, ln in enumerate(lines):
        out.append(f'<text x="{x+18}" y="{y+86+i*24}" font-family="{FONT}" font-size="17" fill="{sub}">{ln}</text>')
    return "\n".join(out)


def arrow(t, x1, y1, x2, y2, label="", lx=None, ly=None):
    a = (f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{t["ink"]}" stroke-width="2.5" fill="none" marker-end="url(#ah)"/>')
    if label:
        lx = lx if lx is not None else (x1 + x2) / 2
        ly = ly if ly is not None else (y1 + y2) / 2 - 8
        a += (f'<text x="{lx}" y="{ly}" text-anchor="middle" font-family="{FONT}" font-size="16" '
              f'font-style="italic" fill="{t["ink2"]}">{label}</text>')
    return a


def diagram(t):
    w, h = 1200, 560
    parts = [grid(t, w, h),
             f'<defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">'
             f'<path d="M0 0L10 5L0 10z" fill="{t["ink"]}"/></marker></defs>',
             box(t, 30, 220, 180, 120, "Microphone", ["or typing"], "DEVICE"),
             box(t, 280, 30, 320, 156, "Speech to text", ["the browser’s recognizer in", "Chrome and Edge, the server’s", "anywhere else"], "BROWSER OR SERVER"),
             box(t, 280, 206, 320, 156, "Stall listener", ["voice activity, “um” and “uh”", "(FillerNet), held sounds;", "only events leave the device"], "DEVICE · ONNX"),
             box(t, 280, 390, 320, 120, "Help me find a word", ["a button that asks", "at any moment"], "DEVICE", fill=t["primary"], ink=t["primary_ink"]),
             box(t, 660, 196, 240, 168, "Stall detector", ["a pause past your", "threshold, a filler,", "“what’s it called”"], "SERVER"),
             box(t, 950, 24, 220, 166, "Word model", ["starts at pause onset;", "the conversation and", "My words as hints"], "SERVER"),
             f'<rect x="950" y="220" width="220" height="130" rx="18" fill="{t["thing"]}"/>'
             f'<rect x="950" y="338" width="220" height="12" rx="6" fill="{CARD_INK}" fill-opacity=".16"/>'
             f'<text x="970" y="250" font-family="{FONT}" font-size="15" font-weight="700" fill="{CARD_INK}">DEVICE</text>'
             f'<text x="968" y="300" font-family="{FONT}" font-size="44" font-weight="800" fill="{CARD_INK}">toaster</text>'
             f'<text x="970" y="330" font-family="{FONT}" font-size="17" font-weight="700" fill="{CARD_INK}">tap to hear · Yes · No</text>',
             box(t, 950, 400, 220, 120, "History", ["kept on the device;", "print or CSV"], "DEVICE"),
             arrow(t, 210, 260, 278, 130),
             arrow(t, 210, 290, 278, 280),
             arrow(t, 600, 110, 658, 240, "words", 650, 160),
             arrow(t, 600, 280, 658, 280, "events", 628, 268),
             arrow(t, 600, 450, 658, 330, "request", 648, 420),
             arrow(t, 900, 230, 948, 120, "sentence", 880, 150),
             arrow(t, 1060, 190, 1060, 218),
             arrow(t, 1060, 350, 1060, 398)]
    body = "\n".join(parts)
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="t">
<title id="t">How Echo gets from speech to a word card: the microphone feeds speech to text and an on-device stall listener; their words and events, or a Help request, reach the server's stall detector; the word model, started at pause onset with the conversation and My words as hints, returns the word card, and Yes or No goes into the history on the device.</title>
{body}
</svg>
'''


for name, t in THEMES.items():
    (OUT / f"banner-{name}.svg").write_text(banner(t))
    (OUT / f"how-it-works-{name}.svg").write_text(diagram(t))
print("ok")
