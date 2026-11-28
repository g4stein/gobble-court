"""Court artwork: the 1974 woodcut turkey mugshot (SVG) and the official decree (PDF).

``render_turkey_mugshot_svg`` builds a pen-and-ink style SVG by hand. Every
variation (tail fan, hatch angle/spacing, head tilt, stance) comes from a
``random.Random`` seeded with the defendant's ``mugshot_seed``, so the same repo
always gets the same mugshot. Every interpolated string is XML-escaped.

``generate_pardon_pdf`` draws a 1-page "Federal Turkey Tribunal" decree with
ReportLab for both PARDON and ROAST verdicts.
"""

from __future__ import annotations

import hashlib
import math
import random
from datetime import timezone
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from court.verdict import Verdict

INK = "#1b1611"
PAPER = "#f3ead3"
CRIMSON = "#b3122e"

_W, _H = 400, 520
_FLOOR_Y = 480
_PX_PER_INCH = 10


def _esc(value: object) -> str:
    return _xml_escape(str(value), {'"': "&quot;", "'": "&apos;"})


def _f(v: float) -> str:
    return f"{v:.1f}"


# --------------------------------------------------------------------------- #
# Accessory detection
# --------------------------------------------------------------------------- #
def accessories_for(charges: list[str], verdict: str) -> set[str]:
    """Map charge ids/titles and the verdict to accessory names."""
    norm = " ".join(str(c) for c in charges).upper().replace("-", "_").replace(" ", "_")
    found: set[str] = set()
    if "ABANDON" in norm:
        found.add("cobwebs")
    if "MALICIOUS_INSTALL" in norm or "MALICIOUS" in norm:
        found.add("bandit_mask")
    if "TYPOSQUAT" in norm:
        found.add("monocle")
    if "CVE" in norm:
        found.add("biohazard")
    v = str(verdict).upper()
    if v == "PARDON":
        found.add("laurel")
    elif v == "ROAST":
        found.add("roasted_stamp")
    return found


# --------------------------------------------------------------------------- #
# SVG pieces
# --------------------------------------------------------------------------- #
def _height_chart() -> str:
    parts = []
    for inches in range(12, 43, 6):
        y = _FLOOR_Y - inches * _PX_PER_INCH
        label = f"{inches // 12}'{inches % 12}\""
        parts.append(f'<line x1="18" y1="{y}" x2="382" y2="{y}" stroke="{INK}" stroke-width="1.6"/>')
        parts.append(
            f'<text x="22" y="{y - 4}" font-family="Courier New, monospace" font-size="12" '
            f'font-weight="bold" fill="{INK}">{_esc(label)}</text>'
        )
        parts.append(
            f'<text x="378" y="{y - 4}" text-anchor="end" font-family="Courier New, monospace" '
            f'font-size="12" font-weight="bold" fill="{INK}">{_esc(label)}</text>'
        )
    for inches in range(12, 43, 2):
        if inches % 6:
            y = _FLOOR_Y - inches * _PX_PER_INCH
            parts.append(f'<line x1="18" y1="{y}" x2="34" y2="{y}" stroke="{INK}" stroke-width="0.8"/>')
            parts.append(f'<line x1="366" y1="{y}" x2="382" y2="{y}" stroke="{INK}" stroke-width="0.8"/>')
    parts.append(f'<line x1="10" y1="{_FLOOR_Y}" x2="390" y2="{_FLOOR_Y}" stroke="{INK}" stroke-width="3"/>')
    return "\n".join(parts)


def _tail_fan(rng: random.Random, cx: float, cy: float, uid: str) -> str:
    n = rng.randint(7, 11)
    radius = rng.uniform(118, 138)
    spread = rng.uniform(150, 170)
    start = 270 - spread / 2
    parts = []
    for i in range(n):
        ang = math.radians(start + spread * i / (n - 1))
        r = radius * rng.uniform(0.93, 1.03)
        tx, ty = cx + r * math.cos(ang), cy + r * math.sin(ang)
        mx, my = cx + r * 0.5 * math.cos(ang), cy + r * 0.5 * math.sin(ang)
        deg = math.degrees(ang)
        width = rng.uniform(15, 19)
        parts.append(
            f'<ellipse cx="{_f(mx)}" cy="{_f(my)}" rx="{_f(r / 2)}" ry="{_f(width)}" '
            f'transform="rotate({_f(deg)} {_f(mx)} {_f(my)})" fill="url(#hatch-{uid})" '
            f'stroke="{INK}" stroke-width="2"/>'
        )
        parts.append(
            f'<line x1="{_f(cx)}" y1="{_f(cy)}" x2="{_f(tx)}" y2="{_f(ty)}" stroke="{INK}" stroke-width="1.4"/>'
        )
        # Banded "eye" near each feather tip, the classic woodcut tail band.
        for band in (0.78, 0.86):
            bx, by = cx + r * band * math.cos(ang), cy + r * band * math.sin(ang)
            parts.append(
                f'<ellipse cx="{_f(bx)}" cy="{_f(by)}" rx="3.2" ry="{_f(width * 0.8)}" '
                f'transform="rotate({_f(deg)} {_f(bx)} {_f(by)})" fill="{INK}"/>'
            )
    return "\n".join(parts)


def _body(rng: random.Random, cx: float, uid: str) -> str:
    parts = [
        f'<ellipse cx="{_f(cx)}" cy="340" rx="80" ry="70" fill="{PAPER}" stroke="{INK}" stroke-width="2.8"/>',
        f'<ellipse cx="{_f(cx)}" cy="340" rx="80" ry="70" fill="url(#hatch-{uid})"/>',
    ]
    rows = rng.randint(4, 6)
    for row in range(rows):
        y = 292 + row * 15
        half = 62 - abs(row - rows / 2) * 6
        step = rng.choice((12, 13, 14))
        x = cx - half
        while x < cx + half - step:
            parts.append(
                f'<path d="M{_f(x)} {y} q{step / 2:.1f} {rng.uniform(7, 10):.1f} {step} 0" '
                f'fill="{PAPER}" stroke="{INK}" stroke-width="1.5"/>'
            )
            x += step
    return "\n".join(parts)


def _wings(cx: float, uid: str) -> str:
    left = (
        f"M{_f(cx - 62)} 300 C{_f(cx - 98)} 318 {_f(cx - 104)} 362 {_f(cx - 90)} 392 "
        f"l8 -9 l6 10 l7 -9 l6 9 C{_f(cx - 58)} 360 {_f(cx - 52)} 330 {_f(cx - 62)} 300 Z"
    )
    right = (
        f"M{_f(cx + 62)} 300 C{_f(cx + 98)} 318 {_f(cx + 104)} 362 {_f(cx + 90)} 392 "
        f"l-8 -9 l-6 10 l-7 -9 l-6 9 C{_f(cx + 58)} 360 {_f(cx + 52)} 330 {_f(cx + 62)} 300 Z"
    )
    return "\n".join(
        f'<path d="{d}" fill="url(#xhatch-{uid})" stroke="{INK}" stroke-width="2.4" stroke-linejoin="round"/>'
        for d in (left, right)
    )


def _neck_and_head(cx: float, hx: float, hy: float, uid: str) -> str:
    neck = (
        f"M{_f(cx - 20)} 300 C{_f(cx - 24)} 252 {_f(hx - 16)} {_f(hy + 44)} {_f(hx - 12)} {_f(hy + 10)} "
        f"L{_f(hx + 12)} {_f(hy + 10)} C{_f(hx + 14)} {_f(hy + 44)} {_f(cx + 22)} 252 {_f(cx + 20)} 300 Z"
    )
    parts = [f'<path d="{neck}" fill="{PAPER}" stroke="{INK}" stroke-width="2.4"/>']
    for k in range(5):
        t = 0.2 + k * 0.15
        wx = cx + (hx - cx) * t
        wy = 300 + (hy + 10 - 300) * t
        parts.append(f'<path d="M{_f(wx - 9)} {_f(wy)} q9 5 18 0" fill="none" stroke="{INK}" stroke-width="1.2"/>')
    parts += [
        f'<circle cx="{_f(hx)}" cy="{_f(hy)}" r="18" fill="{PAPER}" stroke="{INK}" stroke-width="2.6"/>',
        f'<circle cx="{_f(hx)}" cy="{_f(hy)}" r="18" fill="url(#hatch-{uid})" opacity="0.55"/>',
        # beak
        f'<path d="M{_f(hx + 15)} {_f(hy - 3)} L{_f(hx + 33)} {_f(hy + 3)} L{_f(hx + 15)} {_f(hy + 8)} Z" '
        f'fill="{INK}"/>',
        # snood drooping over the beak
        f'<path d="M{_f(hx + 9)} {_f(hy - 15)} q12 4 10 26" fill="none" stroke="{INK}" '
        f'stroke-width="4.5" stroke-linecap="round"/>',
        # wattle
        f'<path d="M{_f(hx + 9)} {_f(hy + 13)} q5 15 -5 19 q-6 -7 -2 -18 Z" fill="{INK}"/>',
        # eye with highlight
        f'<circle cx="{_f(hx + 6)}" cy="{_f(hy - 4)}" r="3.6" fill="{INK}"/>',
        f'<circle cx="{_f(hx + 7.2)}" cy="{_f(hy - 5.2)}" r="1.1" fill="{PAPER}"/>',
    ]
    return "\n".join(parts)


def _legs(rng: random.Random, cx: float) -> str:
    spread = rng.uniform(22, 34)
    splay = rng.uniform(-6, 6)
    parts = []
    for side in (-1, 1):
        top_x = cx + side * spread * 0.7
        foot_x = cx + side * spread + splay
        parts.append(
            f'<line x1="{_f(top_x)}" y1="404" x2="{_f(foot_x)}" y2="{_FLOOR_Y - 2}" stroke="{INK}" '
            f'stroke-width="5" stroke-linecap="round"/>'
        )
        for dx in (-13, 0, 13):
            parts.append(
                f'<line x1="{_f(foot_x)}" y1="{_FLOOR_Y - 2}" x2="{_f(foot_x + dx)}" y2="{_FLOOR_Y - 1}" '
                f'stroke="{INK}" stroke-width="3" stroke-linecap="round"/>'
            )
        for k in range(3):  # scaly leg rings
            ly = 440 + k * 10
            lx = top_x + (foot_x - top_x) * (ly - 404) / (_FLOOR_Y - 406)
            parts.append(f'<line x1="{_f(lx - 4)}" y1="{ly}" x2="{_f(lx + 4)}" y2="{ly}" stroke="{PAPER}" stroke-width="1"/>')
    return "\n".join(parts)


def _placard(cx: float, case_id: str) -> str:
    text = case_id if len(case_id) <= 28 else case_id[:27] + "\u2026"
    size = max(9.0, min(18.0, 300.0 / max(len(text), 1)))
    return "\n".join(
        [
            f'<rect x="{_f(cx - 88)}" y="370" width="176" height="64" fill="{INK}" stroke="{INK}" stroke-width="2"/>',
            f'<rect x="{_f(cx - 83)}" y="375" width="166" height="54" fill="none" stroke="{PAPER}" stroke-width="0.8"/>',
            f'<text x="{_f(cx)}" y="389" text-anchor="middle" font-family="Courier New, monospace" '
            f'font-size="9" letter-spacing="2" fill="{PAPER}">FEDERAL TURKEY TRIBUNAL</text>',
            f'<text x="{_f(cx)}" y="409" text-anchor="middle" font-family="Courier New, monospace" '
            f'font-size="{size:.1f}" font-weight="bold" fill="{PAPER}">{_esc(text)}</text>',
            f'<text x="{_f(cx)}" y="424" text-anchor="middle" font-family="Courier New, monospace" '
            f'font-size="8" letter-spacing="1.5" fill="{PAPER}">GOBBLE COURT \u00b7 1974</text>',
        ]
    )


def _cobweb(x: float, y: float, sx: int, sy: int) -> str:
    parts = []
    spokes = [(math.cos(math.radians(a)), math.sin(math.radians(a))) for a in (0, 22, 45, 68, 90)]
    for dx, dy in spokes:
        parts.append(
            f'<line x1="{_f(x)}" y1="{_f(y)}" x2="{_f(x + sx * dx * 70)}" y2="{_f(y + sy * dy * 70)}" '
            f'stroke="{INK}" stroke-width="0.9"/>'
        )
    for ring in (18, 34, 52):
        pts = [(x + sx * dx * ring, y + sy * dy * ring) for dx, dy in spokes]
        d = f"M{_f(pts[0][0])} {_f(pts[0][1])}"
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            mx, my = (ax + bx) / 2, (ay + by) / 2
            # sag toward the corner
            qx, qy = mx - sx * ring * 0.08, my - sy * ring * 0.08
            d += f" Q{_f(qx)} {_f(qy)} {_f(bx)} {_f(by)}"
        parts.append(f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="0.9"/>')
    return "\n".join(parts)


def _bandit_mask(hx: float, hy: float) -> str:
    return "\n".join(
        [
            f'<path d="M{_f(hx - 19)} {_f(hy - 10)} L{_f(hx + 19)} {_f(hy - 11)} L{_f(hx + 18)} {_f(hy + 1)} '
            f'L{_f(hx - 18)} {_f(hy + 1)} Z" fill="{INK}"/>',
            f'<path d="M{_f(hx - 18)} {_f(hy - 6)} q-14 -6 -22 2 M{_f(hx - 18)} {_f(hy - 3)} q-12 6 -20 10" '
            f'fill="none" stroke="{INK}" stroke-width="3" stroke-linecap="round"/>',
            f'<ellipse cx="{_f(hx + 6)}" cy="{_f(hy - 4.5)}" rx="5" ry="3.6" fill="{PAPER}"/>',
            f'<circle cx="{_f(hx + 6)}" cy="{_f(hy - 4.5)}" r="2.4" fill="{INK}"/>',
        ]
    )


def _monocle(hx: float, hy: float) -> str:
    return "\n".join(
        [
            f'<circle cx="{_f(hx + 6)}" cy="{_f(hy - 4)}" r="7.5" fill="{PAPER}" fill-opacity="0.25" '
            f'stroke="{INK}" stroke-width="2.2"/>',
            f'<path d="M{_f(hx + 9)} {_f(hy + 3)} C{_f(hx + 20)} {_f(hy + 40)} {_f(hx + 30)} {_f(hy + 70)} '
            f'{_f(hx + 22)} {_f(hy + 110)}" fill="none" stroke="{INK}" stroke-width="1.2" stroke-dasharray="2 2"/>',
        ]
    )


def _biohazard(x: float, y: float) -> str:
    parts = [f'<circle cx="{_f(x)}" cy="{_f(y)}" r="17" fill="{PAPER}" stroke="{INK}" stroke-width="2.4"/>']
    for a in (-90, 30, 150):
        rx, ry = x + 6 * math.cos(math.radians(a)), y + 6 * math.sin(math.radians(a))
        parts.append(f'<circle cx="{_f(rx)}" cy="{_f(ry)}" r="6.2" fill="none" stroke="{INK}" stroke-width="2.6"/>')
    parts.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="2.6" fill="{INK}"/>')
    parts.append(f'<circle cx="{_f(x)}" cy="{_f(y)}" r="10.5" fill="none" stroke="{INK}" stroke-width="1" stroke-dasharray="3 2"/>')
    return "\n".join(parts)


def _laurel(hx: float, hy: float) -> str:
    parts = []
    for side in (-1, 1):
        for i in range(6):
            a = math.radians(-90 + side * (25 + i * 22))
            lx, ly = hx + 24 * math.cos(a), hy - 4 + 24 * math.sin(a)
            deg = math.degrees(a) + 90
            parts.append(
                f'<ellipse cx="{_f(lx)}" cy="{_f(ly)}" rx="3.4" ry="7.5" transform="rotate({_f(deg + side * 30)} '
                f'{_f(lx)} {_f(ly)})" fill="{INK}" stroke="{PAPER}" stroke-width="0.6"/>'
            )
    parts.append(f'<path d="M{_f(hx - 22)} {_f(hy + 4)} A24 24 0 0 1 {_f(hx + 22)} {_f(hy + 4)}" fill="none" stroke="{INK}" stroke-width="1.4"/>')
    return "\n".join(parts)


def _roasted_stamp(uid: str) -> str:
    return (
        f'<g transform="rotate(-17 200 300)" opacity="0.86" filter="url(#rough-{uid})">'
        f'<rect x="62" y="262" width="276" height="78" fill="none" stroke="{CRIMSON}" stroke-width="7"/>'
        f'<rect x="72" y="272" width="256" height="58" fill="none" stroke="{CRIMSON}" stroke-width="2"/>'
        f'<text x="200" y="318" text-anchor="middle" font-family="Impact, Arial Black, sans-serif" '
        f'font-size="48" font-weight="bold" letter-spacing="7" fill="{CRIMSON}">ROASTED</text>'
        f"</g>"
    )


def render_turkey_mugshot_svg(seed: str, case_id: str, charges: list[str], verdict: str) -> str:
    """Return a standalone SVG mugshot. Deterministic for a given set of inputs."""
    rng = random.Random(f"gobble:{seed}")
    uid = hashlib.sha256(f"{seed}|{case_id}".encode("utf-8")).hexdigest()[:8]
    accessories = accessories_for(list(charges or []), verdict)

    cx = 200 + rng.uniform(-10, 10)
    hx = cx + rng.uniform(-16, 20)
    hy = 222 + rng.uniform(-12, 8)
    hatch_angle = rng.uniform(20, 70)
    hatch_gap = rng.uniform(3.6, 5.4)
    xhatch_gap = hatch_gap + 1.2

    defs = f"""<defs>
<pattern id="hatch-{uid}" patternUnits="userSpaceOnUse" width="{hatch_gap:.2f}" height="{hatch_gap:.2f}" patternTransform="rotate({hatch_angle:.1f})">
<line x1="0" y1="0" x2="0" y2="{hatch_gap:.2f}" stroke="{INK}" stroke-width="1.1"/></pattern>
<pattern id="xhatch-{uid}" patternUnits="userSpaceOnUse" width="{xhatch_gap:.2f}" height="{xhatch_gap:.2f}" patternTransform="rotate({-hatch_angle:.1f})">
<rect width="{xhatch_gap:.2f}" height="{xhatch_gap:.2f}" fill="{PAPER}"/>
<line x1="0" y1="0" x2="0" y2="{xhatch_gap:.2f}" stroke="{INK}" stroke-width="1"/>
<line x1="0" y1="0" x2="{xhatch_gap:.2f}" y2="0" stroke="{INK}" stroke-width="0.7"/></pattern>
<filter id="rough-{uid}" x="-5%" y="-5%" width="110%" height="110%">
<feTurbulence type="fractalNoise" baseFrequency="0.045" numOctaves="2" seed="{rng.randint(1, 999)}"/>
<feDisplacementMap in="SourceGraphic" scale="2.4"/></filter>
</defs>"""

    turkey = [
        _tail_fan(rng, cx, 330, uid),
        _legs(rng, cx),
        _body(rng, cx, uid),
        _neck_and_head(cx, hx, hy, uid),
        _wings(cx, uid),
        _placard(cx, str(case_id)),
    ]
    if "biohazard" in accessories:
        turkey.append(_biohazard(cx + 48, 318))
    if "bandit_mask" in accessories:
        turkey.append(_bandit_mask(hx, hy))
    if "monocle" in accessories:
        turkey.append(_monocle(hx, hy))
    if "laurel" in accessories:
        turkey.append(_laurel(hx, hy))

    overlays = []
    if "cobwebs" in accessories:
        # Dusty bottom corners, clear of the height-chart labels.
        overlays.append(_cobweb(8, _FLOOR_Y, 1, -1))
        overlays.append(_cobweb(392, _FLOOR_Y, -1, -1))
    if "roasted_stamp" in accessories:
        overlays.append(_roasted_stamp(uid))

    title = (
        f'<text x="200" y="28" text-anchor="middle" font-family="Georgia, Times New Roman, serif" '
        f'font-size="15" font-weight="bold" letter-spacing="3" fill="{INK}">'
        f"FEDERAL TURKEY TRIBUNAL \u00b7 1974</text>"
    )
    footer = (
        f'<text x="200" y="503" text-anchor="middle" font-family="Courier New, monospace" font-size="11" '
        f'letter-spacing="2" fill="{INK}">VERDICT: {_esc(str(verdict).upper())}</text>'
    )
    accessory_note = ", ".join(sorted(accessories)) or "none"

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_W} {_H}" width="{_W}" height="{_H}" '
        f'role="img" aria-label="Woodcut turkey mugshot for case {_esc(case_id)}" '
        f'data-accessories="{_esc(accessory_note)}">\n'
        f"<title>Turkey mugshot, case {_esc(case_id)}</title>\n"
        f"{defs}\n"
        f'<rect width="{_W}" height="{_H}" fill="{PAPER}"/>\n'
        f'<rect x="4" y="4" width="{_W - 8}" height="{_H - 8}" fill="none" stroke="{INK}" stroke-width="2"/>\n'
        f"{title}\n{_height_chart()}\n"
        f'<g filter="url(#rough-{uid})">\n' + "\n".join(turkey) + "\n</g>\n"
        + "\n".join(overlays)
        + f"\n{footer}\n</svg>\n"
    )


# --------------------------------------------------------------------------- #
# PDF decree
# --------------------------------------------------------------------------- #
def _draw_wax_seal(c, x: float, y: float, r: float, label: str) -> None:  # noqa: ANN001 - reportlab canvas
    from reportlab.lib.colors import HexColor

    wax, dark, light = HexColor("#9e1b22"), HexColor("#6d0f15"), HexColor("#c9474d")
    # Irregular blob edge.
    p = c.beginPath()
    steps = 36
    for i in range(steps + 1):
        a = 2 * math.pi * i / steps
        rr = r * (1.0 + 0.07 * math.sin(5 * a) + 0.04 * math.sin(11 * a + 1.3))
        px, py = x + rr * math.cos(a), y + rr * math.sin(a)
        p.moveTo(px, py) if i == 0 else p.lineTo(px, py)
    p.close()
    c.setFillColor(wax)
    c.setStrokeColor(dark)
    c.setLineWidth(1.2)
    c.drawPath(p, fill=1, stroke=1)
    c.setFillColor(dark)
    c.circle(x, y, r * 0.78, fill=1, stroke=0)
    c.setFillColor(wax)
    c.circle(x, y, r * 0.72, fill=1, stroke=0)
    c.setStrokeColor(light)
    c.setLineWidth(0.8)
    c.circle(x, y, r * 0.66, fill=0, stroke=1)
    # Radiating ridges.
    for i in range(24):
        a = 2 * math.pi * i / 24
        c.line(x + r * 0.67 * math.cos(a), y + r * 0.67 * math.sin(a),
               x + r * 0.76 * math.cos(a), y + r * 0.76 * math.sin(a))
    c.setFillColor(light)
    c.setFont("Times-Bold", r * 0.42)
    c.drawCentredString(x, y - r * 0.05, "FTT")
    c.setFont("Times-Roman", r * 0.15)
    c.drawCentredString(x, y - r * 0.36, label)
    c.drawCentredString(x, y + r * 0.42, "MCMLXXIV")


def generate_pardon_pdf(verdict: Verdict, output_path: Path) -> Path:
    """Write the 1-page Federal Turkey Tribunal decree to ``output_path``."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph, Table, TableStyle

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ink, parchment, band = HexColor(INK), HexColor("#f4ecd6"), HexColor("#e6d6ad")
    crimson = HexColor(CRIMSON)
    page_w, page_h = letter
    margin = 54
    content_w = page_w - 2 * margin
    bottom_limit = 150  # keep clear for seal + signature

    def esc(s: object) -> str:
        return _xml_escape(str(s))

    body = ParagraphStyle("body", fontName="Times-Roman", fontSize=9.5, leading=12, textColor=ink)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)
    heading = ParagraphStyle("heading", parent=body, fontName="Times-Bold", fontSize=11, leading=14, spaceBefore=4)
    quote = ParagraphStyle("quote", parent=body, fontName="Times-Italic", fontSize=11, leading=14, alignment=TA_CENTER)

    c = canvas.Canvas(str(output_path), pagesize=letter)
    c.setTitle(f"Federal Turkey Tribunal Decree {verdict.case_id}")
    c.setAuthor("Gobble Court Clerk")
    c.setSubject("1974 Federal Turkey Tribunal Official Decree")

    # Parchment + double legal border.
    c.setFillColor(parchment)
    c.rect(0, 0, page_w, page_h, fill=1, stroke=0)
    c.setStrokeColor(ink)
    c.setLineWidth(2.6)
    c.rect(22, 22, page_w - 44, page_h - 44)
    c.setLineWidth(0.8)
    c.rect(30, 30, page_w - 60, page_h - 60)
    for cx_, cy_ in ((30, 30), (page_w - 30, 30), (30, page_h - 30), (page_w - 30, page_h - 30)):
        c.circle(cx_, cy_, 3, fill=1, stroke=0)

    # Header band.
    top = page_h - 44
    c.setFillColor(band)
    c.rect(38, top - 86, page_w - 76, 86, fill=1, stroke=0)
    c.setFillColor(ink)
    c.setFont("Times-Bold", 24)
    c.drawCentredString(page_w / 2, top - 30, "FEDERAL TURKEY TRIBUNAL")
    c.setFont("Times-Italic", 11)
    c.drawCentredString(page_w / 2, top - 47, "Official Decree of the Gobble Court \u00b7 Established 1974")
    c.setLineWidth(1.5)
    c.line(margin, top - 56, page_w - margin, top - 56)
    c.setLineWidth(0.5)
    c.line(margin, top - 59, page_w - margin, top - 59)
    order = "ORDER OF FULL PARDON" if verdict.verdict == "PARDON" else "ORDER OF ROASTING"
    c.setFont("Times-Bold", 15)
    c.setFillColor(ink if verdict.verdict == "PARDON" else crimson)
    c.drawCentredString(page_w / 2, top - 77, order)
    c.setFillColor(ink)

    y = top - 100

    def draw(flowable, height_cap: float | None = None) -> bool:
        nonlocal y
        _, h = flowable.wrapOn(c, content_w, page_h)
        if y - h < bottom_limit or (height_cap is not None and h > height_cap):
            return False
        flowable.drawOn(c, margin, y - h)
        y -= h + 4
        return True

    d = verdict.defendant
    who = d.full_name or (f"{d.github_login}/{d.repo}" if d.repo else d.github_login)
    filed = verdict.created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = [
        ["Case No.", verdict.case_id, "Filed", filed],
        ["Defendant", who, "Version", f"v{verdict.version}"],
        ["Repository", d.html_url or d.profile_url or "-", "Days idle", "-" if d.days_idle is None else str(d.days_idle)],
        ["Language", d.language or "-", "Stars", str(d.stars)],
    ]
    meta_rows = [[Paragraph(f"<b>{esc(a)}</b>", small), Paragraph(esc(b), small),
                  Paragraph(f"<b>{esc(cc)}</b>", small), Paragraph(esc(dd), small)] for a, b, cc, dd in meta]
    meta_tbl = Table(meta_rows, colWidths=[62, content_w - 62 - 58 - 110, 58, 110])
    meta_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, ink),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, ink),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    draw(meta_tbl)

    # Charges.
    draw(Paragraph("CHARGES", heading))
    charge_lines = [
        f"<b>{esc(ch.id)}</b> {esc(ch.title)} <i>({esc(ch.severity.replace('_', ' '))})</i>, "
        f"exhibits {esc(', '.join(ch.exhibit_refs))}"
        for ch in verdict.charges[:6]
    ] or ["No charges were brought."]
    if len(verdict.charges) > 6:
        charge_lines.append(f"... and {len(verdict.charges) - 6} further charges on file.")
    draw(Paragraph("<br/>".join(charge_lines), body))

    # Exhibits table with real URLs.
    draw(Paragraph("EXHIBITS", heading))
    max_rows = 8
    rows = [[Paragraph(f"<b>{h}</b>", small) for h in ("ID", "Source", "Title", "URL")]]
    for ev in verdict.evidence[:max_rows]:
        url = ev.url or "-"
        url_cell = (
            f'<link href="{esc(url)}" color="#1b3a6b">{esc(url[:140])}</link>'
            if url.lower().startswith(("http://", "https://")) else esc(url)
        )
        rows.append([Paragraph(esc(ev.id), small), Paragraph(esc(ev.source), small),
                     Paragraph(esc(ev.title[:120]), small), Paragraph(url_cell, small)])
    if len(rows) == 1:
        rows.append([Paragraph("-", small), Paragraph("-", small), Paragraph("No exhibits entered.", small), Paragraph("-", small)])
    if len(verdict.evidence) > max_rows:
        rows.append([Paragraph("", small), Paragraph("", small),
                     Paragraph(f"+{len(verdict.evidence) - max_rows} more exhibits in the dossier", small), Paragraph("", small)])
    ex_tbl = Table(rows, colWidths=[30, 58, 170, content_w - 258], repeatRows=1)
    ex_tbl.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.8, ink),
        ("INNERGRID", (0, 0), (-1, -1), 0.3, ink),
        ("BACKGROUND", (0, 0), (-1, 0), band),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    if not draw(ex_tbl):
        draw(Paragraph(f"{len(verdict.evidence)} exhibits on file; see the dossier for the full table.", body))

    # System-1 gate.
    draw(Paragraph("SYSTEM-1 RISK SCREENING", heading))
    gate = verdict.system1_gate
    if gate is None:
        gate_text = (
            f"No System-1 screening on record. Model-reported confidence: "
            f"{verdict.model_reported_confidence:.2f}."
        )
    elif gate.risk_score is not None or gate.route is not None:
        score = "n/a" if gate.risk_score is None else f"{gate.risk_score:.2f}"
        gate_text = f"Risk score <b>{esc(score)}</b> \u00b7 Route <b>{esc(gate.route or 'n/a')}</b> \u00b7 model {esc(gate.model)}"
    else:
        status = "PASSED" if gate.passed else "FLAGGED"
        gate_text = (
            f"Gate <b>{status}</b> \u00b7 model {esc(gate.model)} \u00b7 model-reported confidence "
            f"{verdict.model_reported_confidence:.2f}"
        )
    if gate is not None and gate.reasons:
        gate_text += "<br/>" + esc("; ".join(gate.reasons))[:400]
    draw(Paragraph(gate_text, body))

    # Weird Uncle.
    remark = verdict.uncle_remark.strip() or "..."
    if len(remark) > 320:
        remark = remark[:319] + "\u2026"
    draw(Paragraph(f"\u201c{esc(remark)}\u201d<br/><font size='9'>\u2014 The Weird Uncle, Amicus Curiae</font>", quote))

    # Signature + seal (fixed position at the bottom).
    c.setStrokeColor(ink)
    c.setLineWidth(0.8)
    c.line(margin, 92, margin + 210, 92)
    c.setFont("Times-Italic", 9)
    c.setFillColor(ink)
    c.drawString(margin, 80, "Presiding Judge, Federal Turkey Tribunal")
    c.setFont("Times-Roman", 8)
    c.drawString(margin, 66, f"Decree {verdict.case_id} \u00b7 v{verdict.version} \u00b7 {filed}")
    c.drawString(margin, 56, "Generated by Gobble Court. AI-assisted proceedings; satire, not legal advice.")
    _draw_wax_seal(c, page_w - margin - 58, 98, 50, verdict.verdict)

    c.showPage()
    c.save()
    return output_path
