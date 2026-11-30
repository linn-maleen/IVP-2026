"""Read analogue clocks using pooled face detection and a polar hand profile."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

@dataclass
class Face:
    """Winning outline and hand pivot in working-image (x, y) coordinates."""

    kind: str
    outline: np.ndarray
    pivot: np.ndarray
    score: float

def read_time(path: str | Path) -> str | None:
    """Return the predicted 12-hour HH:MM string, or None if no face was found."""
    view, face = detect_face(path)
    if face is None:
        return None
    return read_dial(normalize_dial(view, face))


def _boundary_support(points, distance):
    # sample approximately once per pixel along the entire model boundary.
    lengths = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    offsets = np.r_[0, np.cumsum(lengths)]
    samples = np.arange(0, offsets[-1], 1.0)
    closed = np.vstack([points, points[0]])
    sx, sy = [np.rint(np.interp(samples, offsets, axis)).astype(int) for axis in closed.T]
    height, width = distance.shape
    inside = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
    return np.count_nonzero(distance[sy[inside], sx[inside]] <= 2) / len(samples)


# uses our heuristic scoring, look up in report.
# tries to fit ellipses and quads.
def _contours(edges, distance):
    # edges - white canny pixels
    # distance - distance map between pixels and canny pixels (see up)

    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) # dilates the edge pixels and then erodes them preserving connectedness (i.e. water turns to ice, but droplets that touch when they expand become big droplets - no, that's not a gpt example, that's my example, Linn).
    contours, _ = cv2.findContours(joined, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE) #ordered sequences of points that are connected.
    height, width = edges.shape
    proposals = []

    def score_outline(kind, points):
        # kind = "ellipse" | "quad"
        points = np.rint(points).astype(np.int32).reshape(-1, 2)
        x, y = points.T
        if x.min() < 1 or y.min() < 1 or x.max() >= width-1 or y.max() >= height-1:
            return
        area = cv2.contourArea(points)
        if area < 0.001 * width * height:
            return
        support = _boundary_support(points, distance)
        score = support ** 3 * (area / (width * height)) ** 0.25
        proposals.append((score, kind, points))

    for contour in contours:
        if len(contour) < 40:
            continue
        _, _, w, h = cv2.boundingRect(contour)
        if min(w, h) < 16 or max(w, h) > 4 * min(w, h):
            continue
        (cx, cy), (a, b), angle = cv2.fitEllipse(contour)
        if 12 <= min(a, b) and max(a, b) <= min(4 * min(a, b), max(width, height)):
            points = cv2.ellipse2Poly((round(cx), round(cy)), (round(a/2), round(b/2)),
                                     round(angle), 0, 360, 3)
            score_outline("ellipse", points)
        corners = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
        if len(corners) == 4 and cv2.isContourConvex(corners):
            score_outline("quad", corners)

    # Preserve the established precedence when final scores tie.
    return sorted(proposals, key=lambda p: p[0], reverse=True)


_ANGLES = np.deg2rad(np.arange(0, 360, 2))
_DIRECTIONS = np.column_stack([np.cos(_ANGLES), np.sin(_ANGLES)])
_RADII = np.linspace(.14, .72, 30)
_RAYS = _DIRECTIONS[:, None, :] * _RADII[None, :, None]
_PIVOTS = np.array([(x, y) for x in (0, -.08, .08) for y in (0, -.08, .08)])
# A pair closer than 14 degrees may be two views of the same stroke.
_ANGLE_GAP = np.abs(np.arange(180)[:, None] - np.arange(180))
_SEPARATE = np.minimum(_ANGLE_GAP, 180-_ANGLE_GAP) >= 7


# samples a grid of 9 points inside the shape and tries to fit the hands into it, gives a score at the end
def _hand_evidence(gray, outline):
    centre, (width, height), angle = cv2.minAreaRect(outline.astype(np.float32))
    turn = np.deg2rad(angle)
    basis = np.array([[np.cos(turn), -np.sin(turn)],
                      [np.sin(turn),  np.cos(turn)]]) @ np.diag([width/2, height/2])
    # sample in dial coordinates; map points and rays back to image coordinates.
    offsets = _RAYS @ basis.T
    origin = np.asarray(centre) + _PIVOTS @ basis.T
    coords = origin[:, None, None, :] + offsets
    image_dirs = _DIRECTIONS @ basis.T
    unit = image_dirs / np.linalg.norm(image_dirs, axis=1)[:, None]
    normal = np.column_stack([-unit[:, 1], unit[:, 0]])
    flank = normal[:, None, :] * max(1.5, .035 * min(width, height)/2)

    def sample(grid):
        mapped = grid.reshape(-1, len(_RADII), 2).astype(np.float32)
        return cv2.remap(gray, mapped, None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE).reshape(grid.shape[:-1])

    middle = sample(coords)
    left, right = sample(coords - flank), sample(coords + flank)
    # A stripe should be brighter than both neighbours, or darker than both.
    delta1, delta2 = middle-left, middle-right
    stripe = np.maximum(0, np.maximum(np.minimum(delta1, delta2), np.minimum(-delta1, -delta2)))
    strength = stripe / (stripe + 20)
    inner, mid, outer = (part.mean(axis=2) for part in np.split(strength, 3, axis=2))
    short = np.minimum(inner, mid)
    long = np.minimum(short, outer)
    best_score = -1
    for i, pivot in enumerate(origin):
        # For each long-ray direction, take the strongest compatible short ray.
        short_options = np.where(_SEPARATE, short[i][None, :], -1)
        partner = short_options.argmax(axis=1)
        pair_score = long[i] * short[i, partner]
        j = pair_score.argmax()
        if pair_score[j] > best_score:
            best_score = pair_score[j]
            best = (float(np.sqrt(best_score)), pivot)
    return best


def _hough_outlines(gray, view_shape):
    scale = min(1, 960 / gray.shape[1])
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    circles = cv2.HoughCircles(cv2.medianBlur(gray, 5), cv2.HOUGH_GRADIENT,
                               dp=1, minDist=60, param1=100, param2=100,
                               minRadius=60, maxRadius=480)
    factor = np.array(view_shape[:2][::-1]) / gray.shape[::-1]
    for x, y, radius in ([] if circles is None else circles[0]):
        centre = tuple(np.rint((np.array([x, y]) + .5) * factor - .5).astype(int))
        axes = tuple(np.maximum(1, np.rint(radius * factor)).astype(int))
        yield cv2.ellipse2Poly(centre, axes, 0, 0, 360, 3)


def detect_face(path: str | Path) -> tuple[np.ndarray, Face | None]:
    """Return the working RGB view and its best Face, or (view, None)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    # Use the grayscale decoder for Hough, as in the evaluated pipeline.
    hough_gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if color is None or hough_gray is None:
        raise ValueError(f"Could not decode image: {path}")

    scale = min(1, 720 / max(color.shape[:2]))
    view = cv2.resize(color, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    view = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(view, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1), 30, 90, L2gradient=True)
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 5)
    proposals = _contours(edges, distance)
    for outline in _hough_outlines(hough_gray, view.shape):
        support = _boundary_support(outline, distance)
        area = cv2.contourArea(outline) / gray.size
        proposals.append((support**3 * area**.25, "circle", outline))

    hand_gray = gray.astype(np.float32)
    best = None
    for rim_score, kind, outline in proposals:
        hand_score, pivot = _hand_evidence(hand_gray, outline)
        area = cv2.contourArea(outline) / gray.size
        # The rim score already includes area**0.25.
        score = rim_score * area**.5 * hand_score
        if best is None or score > best.score:
            best = Face(kind, outline, pivot, score)
    return view, best


def normalize_dial(view: np.ndarray, face: Face) -> np.ndarray:
    """Centre the pivot at (112, 112) and scale the nominal radius to 96 px."""
    points = face.outline.astype(np.float32)
    _, (a, b), _ = cv2.fitEllipse(points) if len(points) >= 5 else cv2.minAreaRect(points)
    basis = np.eye(2) * (np.sqrt(a*b) / 2) / 96
    affine = np.column_stack((basis, face.pivot - basis @ [112, 112]))
    return cv2.warpAffine(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), affine, (225, 225),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def hand_bearings(dial: np.ndarray) -> tuple[int, int]:
    """Return the hour and minute directions in degrees clockwise from image-up."""
    radius = 96
    warped = cv2.warpPolar(cv2.medianBlur(dial, 5), (radius, 360), (112, 112),
                           radius, cv2.WARP_POLAR_LINEAR)
    _, ink = cv2.threshold(warped, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    inner, outer = int(.15 * radius), int(.60 * radius)
    if ink[:, inner:outer].mean() > 127:
        ink = 255 - ink
    profile = ink[:, inner:outer].mean(axis=1) / 255
    profile = np.convolve(np.tile(profile, 3), np.ones(7) / 7, mode="same")[360:720]
    first = np.argmax(profile)
    distance = abs(np.arange(360) - first)
    second = np.argmax(np.where(np.minimum(distance, 360-distance) > 10, profile, 0))

    # the minute hand generally leaves more ink farther out on the dial.
    if ink[first, outer:].mean() > ink[second, outer:].mean():
        first, second = second, first
    return int((first + 90) % 360), int((second + 90) % 360)


def time_from_bearings(hour_angle: int, minute_angle: int) -> str:
    minute = round(minute_angle / 6) % 60
    hour = round(hour_angle / 30 - minute / 60 - 1) % 12 + 1
    return f"{hour:02d}:{minute:02d}"


def read_dial(dial: np.ndarray) -> str:
    """Read a normalized grayscale dial using image-up as 12. Return HH:MM."""
    return time_from_bearings(*hand_bearings(dial))
