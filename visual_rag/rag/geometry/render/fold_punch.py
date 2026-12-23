"""fold_punch images in the exam style: black on white, one panel per fold stage.

question.png: panels X, Y, Z, ... left to right. Each fold-stage panel shows the
paper as folded so far (solid outline, folded-over flap edges included) over the
original sheet's outline (dotted), with this stage's crease(s) dotted and a curved
arrow showing which way the paper is folded. The last panel shows the fully
folded paper with the punched holes (small hollow circles).

Option images: the unfolded square sheet with its holes.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import LineString

from engine.fold_punch.geometry import SIDES, FoldPunchGeometry, Point, apply_fold, crease_value, outline, unit_square

PANEL_SIZE = 200
MARGIN = 18  # px around the unit square inside a panel
PANEL_GAP = 22
LABEL_HEIGHT = 30
BACKGROUND = (255, 255, 255)
INK = (25, 25, 25)
GHOST = (110, 110, 110)
LINE_WIDTH = 2
DASH, GAP = 5, 4
HOLE_RADIUS = 5
ARROW_LEN = 0.12  # sheet units, each side of the crease
ARROW_HEAD = 8
PANEL_LABELS = "XYZWV"
_SCALE = PANEL_SIZE - 2 * MARGIN


def _px(p: Point) -> tuple[float, float]:
    return (MARGIN + p[0] * _SCALE, MARGIN + (1 - p[1]) * _SCALE)


def _dashed(draw, a, b, color=INK, width=LINE_WIDTH):
    (x1, y1), (x2, y2) = a, b
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos = 0.0
    while pos < length:
        end = min(pos + DASH, length)
        draw.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)], fill=color, width=width)
        pos = end + GAP


def _ghost_sheet(draw):
    corners = [_px(p) for p in list(unit_square().exterior.coords)]
    for a, b in zip(corners, corners[1:]):
        _dashed(draw, a, b, GHOST)


def _paper(draw, layers):
    draw.polygon([_px(p) for p in outline(layers).exterior.coords], fill=BACKGROUND)
    for layer in layers:  # every layer edge: the outline plus any folded-over flap's edge
        draw.line([_px(p) for p in layer.polygon.exterior.coords], fill=INK, width=LINE_WIDTH, joint="curve")


def _holes(draw, points):
    for p in points:
        x, y = _px(p)
        draw.ellipse([x - HOLE_RADIUS, y - HOLE_RADIUS, x + HOLE_RADIUS, y + HOLE_RADIUS], outline=INK, width=LINE_WIDTH)


def _fold_mark(draw, layers, fold):
    """Dotted crease across the paper plus a curved arrow from the flap over the crease."""
    crease = LineString(fold.line()).intersection(outline(layers))
    if crease.is_empty or crease.length == 0:
        return
    coords = [c for g in getattr(crease, "geoms", [crease]) for c in g.coords]
    a, b = min(coords), max(coords)
    _dashed(draw, _px(a), _px(b))
    mid = np.array([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2])
    along = np.array(b) - np.array(a)
    along = along / np.linalg.norm(along)
    normal = np.array([-along[1], along[0]])
    flap_is_high_side = fold.fold_from == SIDES[fold.axis][1]
    if (crease_value(fold.axis, tuple(mid + normal * 1e-3)) > fold.at) != flap_is_high_side:
        normal = -normal  # point `normal` into the flap
    flap = outline(layers).intersection(fold.flap_halfplane())
    depth = max(abs(np.dot(np.array(c) - mid, normal)) for c in flap.exterior.coords) if hasattr(flap, "exterior") else ARROW_LEN
    length = min(ARROW_LEN, 0.6 * depth)
    start, end = mid + normal * length, mid - normal * length
    ctrl = mid + along * length * 1.1
    pts = [_px(tuple((1 - t) ** 2 * start + 2 * (1 - t) * t * ctrl + t ** 2 * end)) for t in np.linspace(0, 1, 24)]
    draw.line(pts, fill=INK, width=LINE_WIDTH, joint="curve")
    (x1, y1), (x2, y2) = pts[-3], pts[-1]
    angle = math.atan2(y2 - y1, x2 - x1)
    for sign in (-1, 1):
        draw.line([(x2, y2), (x2 - ARROW_HEAD * math.cos(angle + sign * 0.45),
                              y2 - ARROW_HEAD * math.sin(angle + sign * 0.45))], fill=INK, width=LINE_WIDTH)


def _panel() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (PANEL_SIZE, PANEL_SIZE), BACKGROUND)
    return image, ImageDraw.Draw(image)


def render_question_image(geometry: FoldPunchGeometry) -> Image.Image:
    panels, k = [], 0
    for stage in geometry.stages:
        image, draw = _panel()
        _ghost_sheet(draw)
        _paper(draw, geometry.snapshots[k])
        layers = geometry.snapshots[k]
        for fold in stage:  # a 2-fold stage draws its 2nd crease on the paper as it is after the 1st
            _fold_mark(draw, layers, fold)
            layers, _ = apply_fold(layers, fold)
        k += len(stage)
        panels.append(image)
    image, draw = _panel()
    _ghost_sheet(draw)
    _paper(draw, geometry.final_layers)
    _holes(draw, geometry.punch_points)
    panels.append(image)

    n = len(panels)
    strip = Image.new("RGB", (n * PANEL_SIZE + (n + 1) * PANEL_GAP, PANEL_SIZE + LABEL_HEIGHT + PANEL_GAP), BACKGROUND)
    draw = ImageDraw.Draw(strip)
    font = ImageFont.load_default(size=20)
    for i, panel in enumerate(panels):
        x = PANEL_GAP + i * (PANEL_SIZE + PANEL_GAP)
        strip.paste(panel, (x, PANEL_GAP // 2))
        draw.text((x + PANEL_SIZE / 2, PANEL_GAP // 2 + PANEL_SIZE + 4), PANEL_LABELS[i], fill=INK, font=font, anchor="mt")
    return strip


def render_option_image(points: list[Point]) -> Image.Image:
    image, draw = _panel()
    draw.line([_px(p) for p in unit_square().exterior.coords], fill=INK, width=LINE_WIDTH, joint="curve")
    _holes(draw, points)
    return image


def save_png(image: Image.Image, path: str) -> None:
    image.save(path, format="PNG", optimize=True)

