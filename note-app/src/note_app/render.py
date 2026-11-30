"""Apply the Gradient B retention scale to engraved noteheads."""

import base64
import math
import re
import struct
import zlib
from xml.etree import ElementTree as ET

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
TRANSLATE = re.compile(r"translate\(\s*([-.\d]+)[ ,]+([-.\d]+)\s*\)")
SCALE = re.compile(r"scale\(\s*([-.\d]+)")
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)


def _tag(name):
    return f"{{{SVG}}}{name}"


def _radius(score):
    if score <= 0.25:
        return 6 * 65 * score ** 2
    knots = (0.25, 0.5, 0.75, 1)
    values = (4.0625, 24.375, 48.75, 73.125)
    slopes = (32.5, 90, 97.5, 97.5)
    for i, threshold in enumerate(knots[1:]):
        if score <= threshold:
            t = (score - knots[i]) / 0.25
            return 6 * (
                (2 * t**3 - 3 * t**2 + 1) * values[i] + (t**3 - 2 * t**2 + t) * 0.25 * slopes[i]
                + (-2 * t**3 + 3 * t**2) * values[i + 1] + (t**3 - t**2) * 0.25 * slopes[i + 1]
            )
    return 6 * values[-1]


def _find_centers(node, scores, x=0.0, y=0.0):
    transform = TRANSLATE.search(node.get("transform", ""))
    if transform:
        dx, dy = map(float, transform.groups())
        x, y = x + dx, y + dy
    note_id = node.get("id")
    if note_id in scores and "note" in node.get("class", "").split():
        for glyph in node.iter(_tag("use")):
            ref = glyph.get(f"{{{XLINK}}}href", glyph.get("href", ""))
            position = TRANSLATE.search(glyph.get("transform", ""))
            if position and ref.startswith(("#E0A", "#E0B")):
                gx, gy = map(float, position.groups())
                scale = SCALE.search(glyph.get("transform", ""))
                mid = 146 * float(scale.group(1)) if scale else 105
                yield note_id, x + gx + mid, y + gy
                break
    for child in node:
        yield from _find_centers(child, scores, x, y)


def _png_chunk(tag, value):
    return struct.pack(">I", len(value)) + tag + value + struct.pack(">I", zlib.crc32(tag + value))


def _halo_field(halos, view_box):
    _, _, page_width, page_height = view_box
    scale = min(2800 / page_width, 2800 / page_height)
    left = math.floor(min(x - r for x, _, r, _ in halos) * scale) - 1
    top = math.floor(min(y - r for _, y, r, _ in halos) * scale) - 1
    width = math.ceil(max(x + r for x, _, r, _ in halos) * scale) - left + 1
    height = math.ceil(max(y + r for _, y, r, _ in halos) * scale) - top + 1
    pixels = bytearray(width * height)
    for x, y, radius, score in halos:
        cx, cy, r = x * scale - left, y * scale - top, radius * scale
        strength = 0.05 + 0.65 * score
        for j in range(max(0, int(cy - r - 1)), min(height, math.ceil(cy + r + 1))):
            yy = (j + 0.5 - cy) ** 2
            for i in range(max(0, int(cx - r - 1)), min(width, math.ceil(cx + r + 1))):
                distance = math.sqrt((i + 0.5 - cx) ** 2 + yy) / r
                if distance >= 1:
                    continue
                if distance <= 0.35:
                    profile = 1
                elif distance <= 0.70:
                    profile = 1.35 - distance
                else:
                    profile = 0.65 - (0.47 / 0.30) * (distance - 0.70)
                alpha = round(255 * strength * profile * min(1, max(0, (1 - distance) * r + 0.5)))
                index = j * width + i
                if alpha > pixels[index]:
                    pixels[index] = alpha
    rgba = bytearray([217, 75, 61, 0]) * (width * height)
    rgba[3::4] = pixels
    raw = b"".join(b"\x00" + rgba[i : i + width * 4] for i in range(0, len(rgba), width * 4))
    header = struct.pack(">2I5B", width, height, 8, 6, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", header) + _png_chunk(b"IDAT", zlib.compress(raw)) + _png_chunk(b"IEND", b"")
    return ET.Element(_tag("image"), {
        "class": "note-app-retention",
        "x": str(left / scale), "y": str(top / scale),
        "width": str(width / scale), "height": str(height / scale),
        "preserveAspectRatio": "none",
        f"{{{XLINK}}}href": "data:image/png;base64," + base64.b64encode(png).decode(),
    })


def overlay_svg(svg, scores, *, dim_unscored=False):
    root = ET.fromstring(svg)
    page = root.find(_tag("svg"))
    drawing = page.find(_tag("g")) if page is not None else None
    if drawing is None:
        raise ValueError("The score renderer returned no drawing.")
    if dim_unscored:
        for note in drawing.iter(_tag("g")):
            if "note" in note.get("class", "").split() and note.get("id") not in scores:
                note.set("opacity", "0.45")
    centers = [center for child in drawing for center in _find_centers(child, scores)]
    halos = [
        (x, y, _radius(scores[note_id]), scores[note_id])
        for note_id, x, y in centers if scores[note_id] > 0
    ]
    if halos:
        drawing.insert(0, _halo_field(halos, list(map(float, page.get("viewBox").split()))))
    description = ET.Element(_tag("desc"))
    description.text = "Black notation with a Gradient B overlay. Larger, darker red halos mark higher retention scores on a fixed 0 to 1 scale."
    if dim_unscored:
        description.text += " Ranks apply within the selected window. Gray notes have no rank in this window."
    root.insert(0, description)
    return ET.tostring(root, encoding="unicode"), {note_id for note_id, _, _ in centers}


def engrave(score, scores):
    import verovio

    toolkit = verovio.toolkit()
    toolkit.setOptions({"inputFrom": "musicxml", "scale": 42, "adjustPageHeight": True, "breaks": "auto"})
    if not toolkit.loadData(score.xml):
        raise ValueError("Verovio could not load the score for engraving.")
    pages = []
    found = set()
    for page in range(1, toolkit.getPageCount() + 1):
        svg, ids = overlay_svg(toolkit.renderToSVG(page), scores)
        pages.append(svg)
        found.update(ids)
    missing = set(scores) - found
    if missing:
        first = ", ".join(sorted(missing)[:3])
        raise ValueError(f"Could not map {len(missing)} scored noteheads to the engraving, including {first}.")
    return pages, toolkit.getVersion()
