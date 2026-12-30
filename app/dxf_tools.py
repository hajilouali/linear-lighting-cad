import io
import math
from typing import Any

import ezdxf
from ezdxf import recover
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from app.geometry import GeometryError, PieceGeometry, Primitive


def _load_dxf(dxf_bytes: bytes):
    try:
        text = dxf_bytes.decode("utf-8", errors="ignore")
        return ezdxf.read(io.StringIO(text))
    except Exception:
        try:
            doc, _auditor = recover.read(io.BytesIO(dxf_bytes))
            return doc
        except Exception as exc:
            raise GeometryError(f"فایل DXF قابل خواندن نیست: {exc}")


def _dist(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _bulge_to_arc(p1: tuple[float, float], p2: tuple[float, float], bulge: float) -> dict[str, Any]:
    """Convert an LWPOLYLINE bulge segment between p1 and p2 into a geometric arc dict."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    chord = math.hypot(dx, dy)
    if chord < 1e-6 or abs(bulge) < 1e-6:
        return {"kind": "line", "p1": p1, "p2": p2}
    theta = 4.0 * math.atan(abs(bulge))
    r = chord / (2.0 * math.sin(theta / 2.0))
    ccw = bulge > 0
    # Center lies perpendicular to chord midpoint
    mx, my = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
    h = r * math.cos(theta / 2.0)
    # Left normal of chord
    nx, ny = -dy / chord, dx / chord
    sign = 1.0 if bulge > 0 else -1.0
    if theta > math.pi:
        sign = -sign
    cx, cy = mx + sign * nx * h, my + sign * ny * h
    a0 = math.atan2(p1[1] - cy, p1[0] - cx)
    a1 = math.atan2(p2[1] - cy, p2[0] - cx)
    return {
        "kind": "arc",
        "p1": p1,
        "p2": p2,
        "cx": cx,
        "cy": cy,
        "r": r,
        "a0": a0,
        "a1": a1,
        "ccw": ccw,
        "angle_rad": theta,
    }


def _iter_exploded_entities(entities, depth: int = 0):
    """Yield geometry entities, recursively exploding AutoCAD INSERT blocks."""
    if depth > 5:
        return
    for e in entities:
        if e.dxftype() == "INSERT":
            try:
                yield from _iter_exploded_entities(e.virtual_entities(), depth + 1)
            except Exception:
                continue
        else:
            yield e


def _extract_raw_edges(msp) -> list[dict[str, Any]]:
    edges: list[dict[str, Any]] = []
    for e in _iter_exploded_entities(msp):
        et = e.dxftype()
        if et == "LINE":
            p1 = (float(e.dxf.start.x), float(e.dxf.start.y))
            p2 = (float(e.dxf.end.x), float(e.dxf.end.y))
            if _dist(p1, p2) > 0.1:
                edges.append({"kind": "line", "p1": p1, "p2": p2})
        elif et == "ARC":
            cx, cy = float(e.dxf.center.x), float(e.dxf.center.y)
            r = float(e.dxf.radius)
            s_rad = math.radians(float(e.dxf.start_angle))
            e_rad = math.radians(float(e.dxf.end_angle))
            sweep = (e_rad - s_rad) % (2 * math.pi)
            if sweep < 1e-4:
                sweep = 2 * math.pi
            p1 = (cx + r * math.cos(s_rad), cy + r * math.sin(s_rad))
            p2 = (cx + r * math.cos(e_rad), cy + r * math.sin(e_rad))
            edges.append({"kind": "arc", "p1": p1, "p2": p2, "cx": cx, "cy": cy, "r": r, "a0": s_rad, "a1": e_rad, "ccw": True, "angle_rad": sweep})
        elif et == "LWPOLYLINE":
            pts = list(e.get_points("xyb"))
            n = len(pts)
            if n < 2:
                continue
            count = n if e.closed else n - 1
            for i in range(count):
                x1, y1, b = pts[i]
                x2, y2, _ = pts[(i + 1) % n]
                if _dist((x1, y1), (x2, y2)) > 0.1:
                    edges.append(_bulge_to_arc((float(x1), float(y1)), (float(x2), float(y2)), float(b)))
        elif et == "SPLINE":
            try:
                pts = [(float(p.x), float(p.y)) for p in e.flattening(2.0)]
                for i in range(len(pts) - 1):
                    if _dist(pts[i], pts[i + 1]) > 0.2:
                        edges.append({"kind": "line", "p1": pts[i], "p2": pts[i + 1]})
            except Exception:
                pass
    return edges


def _edge_tangent(edge: dict[str, Any], at_end: bool) -> float:
    if edge["kind"] == "line":
        p1, p2 = edge["p1"], edge["p2"]
        return math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    ang = edge["a1"] if at_end else edge["a0"]
    return ang + (math.pi / 2.0 if edge["ccw"] else -math.pi / 2.0)


def _reverse_edge(edge: dict[str, Any]) -> dict[str, Any]:
    if edge["kind"] == "line":
        return {"kind": "line", "p1": edge["p2"], "p2": edge["p1"]}
    return {
        "kind": "arc",
        "p1": edge["p2"],
        "p2": edge["p1"],
        "cx": edge["cx"],
        "cy": edge["cy"],
        "r": edge["r"],
        "a0": edge["a1"],
        "a1": edge["a0"],
        "ccw": not edge["ccw"],
        "angle_rad": edge["angle_rad"],
    }


def _edge_length(ed: dict[str, Any]) -> float:
    if ed["kind"] == "line":
        return _dist(ed["p1"], ed["p2"])
    return ed["r"] * ed["angle_rad"]


def _chain_edges(edges: list[dict[str, Any]], tol: float = 1.5) -> list[dict[str, Any]]:
    if not edges:
        return []
    remaining = list(edges)
    chains: list[list[dict[str, Any]]] = []

    while remaining:
        ordered = [remaining.pop(0)]

        # Extend forward
        while remaining:
            end_pt = ordered[-1]["p2"]
            best_i = -1
            best_d = tol
            flip = False
            for i, ed in enumerate(remaining):
                d1 = _dist(end_pt, ed["p1"])
                d2 = _dist(end_pt, ed["p2"])
                if d1 < best_d:
                    best_d, best_i, flip = d1, i, False
                if d2 < best_d:
                    best_d, best_i, flip = d2, i, True
            if best_i == -1:
                break
            nxt = remaining.pop(best_i)
            ordered.append(_reverse_edge(nxt) if flip else nxt)

        # Extend backward
        while remaining:
            start_pt = ordered[0]["p1"]
            best_i = -1
            best_d = tol
            flip = False
            for i, ed in enumerate(remaining):
                d1 = _dist(start_pt, ed["p2"])
                d2 = _dist(start_pt, ed["p1"])
                if d1 < best_d:
                    best_d, best_i, flip = d1, i, False
                if d2 < best_d:
                    best_d, best_i, flip = d2, i, True
            if best_i == -1:
                break
            prv = remaining.pop(best_i)
            ordered.insert(0, _reverse_edge(prv) if flip else prv)

        chains.append(ordered)

    # Prefer longest open axis path over closed title-block frames if an open path exists
    open_chains = [ch for ch in chains if _dist(ch[0]["p1"], ch[-1]["p2"]) > 5.0]
    pool = open_chains if open_chains else chains
    return max(pool, key=lambda ch: sum(_edge_length(e) for e in ch))


def _angle_diff_deg(a1: float, a2: float) -> float:
    d = (a2 - a1 + math.pi) % (2 * math.pi) - math.pi
    return math.degrees(d)


def parse_axis_dxf(
    dxf_bytes: bytes,
    width_mm: float = 54.0,
    auto_smooth: bool = False,
    axis_ref: str = "center",
) -> dict[str, Any]:
    """
    Parse an axis DXF file into a chain spec + continuity diagnostics.
    `axis_ref` specifies whether the DXF curve is the strip's "center", "outer", or "inner" edge.
    Detects kinks (non-tangent angle breaks) and too-tight bends, and can auto-smooth kinks with fillets.
    """
    ref = axis_ref if axis_ref in ("center", "outer", "inner") else "center"
    ref_fa = {"center": "مرکزی", "outer": "لبه بیرونی", "inner": "لبه داخلی"}[ref]

    doc = _load_dxf(dxf_bytes)
    msp = doc.modelspace()

    # Check if there is a single CIRCLE -> ring
    circles = [e for e in _iter_exploded_entities(msp) if e.dxftype() == "CIRCLE"]
    edges = _extract_raw_edges(msp)
    if not edges and circles:
        c = circles[0]
        r = float(c.dxf.radius)
        return {
            "spec": {"shape": "ring", "diameter_mm": round(2 * r, 2), "diameter_ref": ref, "splits": 4},
            "issues": [],
            "has_fixable_issues": False,
            "summary": f"آکس دایره‌ای ({ref_fa}) با قطر {round(2 * r, 1)}mm استخراج شد.",
        }

    if not edges:
        raise GeometryError("هیچ خط یا قوس آکس قابل خواندن در فایل DXF پیدا نشد.")

    ordered = _chain_edges(edges)
    issues: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    min_safe_r = (width_mm + 5.0) if ref == "outer" else (5.0 if ref == "inner" else width_mm / 2.0 + 5.0)
    default_fillet_r = max(min_safe_r, round(width_mm * (1.2 if ref == "outer" else 0.9), 1))

    # Build raw segments and detect kinks / tight arcs
    raw_segs: list[dict[str, Any]] = []
    for i, ed in enumerate(ordered):
        if ed["kind"] == "line":
            length = round(_dist(ed["p1"], ed["p2"]), 2)
            raw_segs.append({"type": "line", "length_mm": length})
        else:
            ang_deg = round(math.degrees(ed["angle_rad"]), 2)
            r = round(ed["r"], 2)
            r_inner_check = (r - width_mm) if ref == "outer" else (r if ref == "inner" else r - width_mm / 2.0)
            if r_inner_check < 1.0:
                issues.append(
                    {
                        "type": "tight_radius",
                        "index": i + 1,
                        "message": f"بخش {i + 1}: شعاع قوس ({r}mm با مبنای {ref_fa}) برای عرض تسمه {width_mm}mm خیلی تند است. پیشنهاد اصلاح: افزایش شعاع به {round(min_safe_r, 1)}mm.",
                    }
                )
                if auto_smooth:
                    r = round(min_safe_r, 2)
            raw_segs.append(
                {
                    "type": "arc",
                    "angle_deg": ang_deg,
                    "radius_mm": r,
                    "direction": "left" if ed["ccw"] else "right",
                    "arc_ref": ref,
                }
            )

    # Check tangency breaks between consecutive edges
    kinks: dict[int, float] = {}
    for i in range(len(ordered) - 1):
        t_out = _edge_tangent(ordered[i], at_end=True)
        t_in = _edge_tangent(ordered[i + 1], at_end=False)
        diff = _angle_diff_deg(t_out, t_in)
        if abs(diff) > 2.0:
            kinks[i] = diff
            issues.append(
                {
                    "type": "kink",
                    "index": i + 1,
                    "angle_break_deg": round(abs(diff), 1),
                    "message": f"شکست زاویه ({round(abs(diff), 1)}°) بین بخش {i + 1} و {i + 2}. پیشنهاد اصلاح: تبدیل شکست به قوس نرم با شعاع {default_fillet_r}mm.",
                }
            )

    # Assemble final segments (if auto_smooth=True, insert smooth fillet arcs at kinks & trim adjacent lines)
    for i, seg in enumerate(raw_segs):
        segments.append(dict(seg))
        if i in kinks and auto_smooth:
            diff = kinks[i]
            ang_abs = abs(diff)
            direction = "left" if diff > 0 else "right"
            r_fillet = default_fillet_r
            trim = r_fillet * math.tan(math.radians(min(ang_abs, 170.0)) / 2.0)
            # Trim previous line if long enough
            if segments[-1]["type"] == "line" and segments[-1]["length_mm"] > trim + 5.0:
                segments[-1]["length_mm"] = round(segments[-1]["length_mm"] - trim, 2)
            # Trim next line if long enough
            if i + 1 < len(raw_segs) and raw_segs[i + 1]["type"] == "line" and raw_segs[i + 1]["length_mm"] > trim + 5.0:
                raw_segs[i + 1]["length_mm"] = round(raw_segs[i + 1]["length_mm"] - trim, 2)
            segments.append(
                {
                    "type": "arc",
                    "angle_deg": round(ang_abs, 2),
                    "radius_mm": r_fillet,
                    "direction": direction,
                    "arc_ref": ref,
                }
            )

    return {
        "spec": {"shape": "chain", "segments": segments},
        "issues": issues,
        "has_fixable_issues": len(issues) > 0,
        "auto_smoothed": auto_smooth,
        "summary": f"{len(segments)} بخش از فایل آکس ({ref_fa}) استخراج شد" + (f" ({len(issues)} مورد شکست/انحنا شناسایی شد)." if issues else " (مسیر کاملاً نرم و پیوسته است)."),
    }


def parse_cutout_dxf(dxf_bytes: bytes) -> dict[str, Any]:
    """
    Parse a custom suspension-hole cutout DXF (e.g. keyhole/slot for wire chandelier hanger).
    Centers all primitives around (0, 0) and returns serializable primitives + bounding dimensions.
    """
    doc = _load_dxf(dxf_bytes)
    msp = doc.modelspace()
    prims: list[dict[str, Any]] = []
    xs: list[float] = []
    ys: list[float] = []

    for e in _iter_exploded_entities(msp):
        et = e.dxftype()
        if et == "LINE":
            x1, y1 = float(e.dxf.start.x), float(e.dxf.start.y)
            x2, y2 = float(e.dxf.end.x), float(e.dxf.end.y)
            prims.append({"kind": "line", "data": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}})
            xs.extend([x1, x2])
            ys.extend([y1, y2])
        elif et == "CIRCLE":
            cx, cy, r = float(e.dxf.center.x), float(e.dxf.center.y), float(e.dxf.radius)
            prims.append({"kind": "circle", "data": {"cx": cx, "cy": cy, "r": r}})
            xs.extend([cx - r, cx + r])
            ys.extend([cy - r, cy + r])
        elif et == "ARC":
            cx, cy, r = float(e.dxf.center.x), float(e.dxf.center.y), float(e.dxf.radius)
            s, en = float(e.dxf.start_angle), float(e.dxf.end_angle)
            prims.append({"kind": "arc", "data": {"cx": cx, "cy": cy, "r": r, "start_deg": s, "end_deg": en}})
            xs.extend([cx - r, cx + r])
            ys.extend([cy - r, cy + r])
        elif et == "SPLINE" or et == "ELLIPSE":
            try:
                pts = [(float(p.x), float(p.y)) for p in e.flattening(0.5)]
                for i in range(len(pts) - 1):
                    x1, y1 = pts[i]
                    x2, y2 = pts[i + 1]
                    prims.append({"kind": "line", "data": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}})
                    xs.extend([x1, x2])
                    ys.extend([y1, y2])
            except Exception:
                pass
        elif et == "LWPOLYLINE":
            pts = list(e.get_points("xyb"))
            n = len(pts)
            count = n if e.closed else n - 1
            for i in range(count):
                x1, y1, b = pts[i]
                x2, y2, _ = pts[(i + 1) % n]
                ed = _bulge_to_arc((float(x1), float(y1)), (float(x2), float(y2)), float(b))
                if ed["kind"] == "line":
                    prims.append({"kind": "line", "data": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}})
                else:
                    s_deg = math.degrees(ed["a0"] if ed["ccw"] else ed["a1"]) % 360.0
                    e_deg = math.degrees(ed["a1"] if ed["ccw"] else ed["a0"]) % 360.0
                    prims.append({"kind": "arc", "data": {"cx": ed["cx"], "cy": ed["cy"], "r": ed["r"], "start_deg": s_deg, "end_deg": e_deg}})
                xs.extend([float(x1), float(x2)])
                ys.extend([float(y1), float(y2)])

    if not prims:
        raise GeometryError("هیچ طرح سوراخی در فایل DXF یافت نشد.")

    cx0 = (min(xs) + max(xs)) / 2.0
    cy0 = (min(ys) + max(ys)) / 2.0
    centered: list[dict[str, Any]] = []
    for p in prims:
        d = dict(p["data"])
        if p["kind"] == "line":
            d["x1"] = round(d["x1"] - cx0, 3)
            d["x2"] = round(d["x2"] - cx0, 3)
            d["y1"] = round(d["y1"] - cy0, 3)
            d["y2"] = round(d["y2"] - cy0, 3)
        else:
            d["cx"] = round(d["cx"] - cx0, 3)
            d["cy"] = round(d["cy"] - cy0, 3)
        centered.append({"kind": p["kind"], "data": d})

    return {
        "primitives": centered,
        "width_mm": round(max(xs) - min(xs), 2),
        "height_mm": round(max(ys) - min(ys), 2),
    }


def _close_micro_gaps(lines: list[LineString], max_gap: float = 2.0) -> list[LineString]:
    """Connect dangling open endpoints within `max_gap` mm so hand-trimmed AutoCAD contours close cleanly."""
    if not lines:
        return lines
    endpoints: list[tuple[float, float]] = []
    for ls in lines:
        c = ls.coords
        endpoints.append((float(c[0][0]), float(c[0][1])))
        endpoints.append((float(c[-1][0]), float(c[-1][1])))

    # Grid-bucket endpoints by 0.2mm to quickly find unmatched (degree-1) endpoints
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(endpoints):
        key = (round(x / 0.2), round(y / 0.2))
        buckets.setdefault(key, []).append(idx)

    dangling: list[tuple[float, float]] = []
    for idx, (x, y) in enumerate(endpoints):
        kx, ky = round(x / 0.2), round(y / 0.2)
        matched = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((kx + dx, ky + dy), ()):
                    if j != idx and _dist((x, y), endpoints[j]) <= 0.15:
                        matched = True
                        break
                if matched:
                    break
            if matched:
                break
        if not matched:
            dangling.append((x, y))

    if len(dangling) < 2:
        return lines

    used = [False] * len(dangling)
    extra: list[LineString] = []
    for i in range(len(dangling)):
        if used[i]:
            continue
        best_j = -1
        best_d = max_gap
        for j in range(i + 1, len(dangling)):
            if used[j]:
                continue
            d = _dist(dangling[i], dangling[j])
            if 0.01 < d <= best_d:
                best_d = d
                best_j = j
        if best_j != -1:
            used[i] = True
            used[best_j] = True
            extra.append(LineString([dangling[i], dangling[best_j]]))
    return lines + extra


def parse_presplit_dxf(dxf_bytes: bytes) -> list[dict[str, Any]]:
    """
    Parse a user-edited DXF containing multiple pre-split closed pieces (and their interior holes)
    into a list of PieceGeometry objects ready for sheet nesting.
    """
    doc = _load_dxf(dxf_bytes)
    msp = doc.modelspace()

    lines_for_poly: list[LineString] = []
    raw_prims: list[tuple[Primitive, tuple[float, float]]] = []
    circles: list[tuple[float, float, float]] = []

    for e in _iter_exploded_entities(msp):
        et = e.dxftype()
        if et == "LINE":
            p1 = (float(e.dxf.start.x), float(e.dxf.start.y))
            p2 = (float(e.dxf.end.x), float(e.dxf.end.y))
            if _dist(p1, p2) > 0.05:
                lines_for_poly.append(LineString([p1, p2]))
                raw_prims.append((Primitive("line", {"x1": p1[0], "y1": p1[1], "x2": p2[0], "y2": p2[1]}), ((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2)))
        elif et == "ARC":
            cx, cy, r = float(e.dxf.center.x), float(e.dxf.center.y), float(e.dxf.radius)
            s_deg, e_deg = float(e.dxf.start_angle), float(e.dxf.end_angle)
            s_rad, e_rad = math.radians(s_deg), math.radians(e_deg)
            sweep = (e_rad - s_rad) % (2 * math.pi)
            if sweep < 1e-4:
                sweep = 2 * math.pi
            n = max(16, int(math.ceil(sweep / (math.pi / 36))))
            pts = [(cx + r * math.cos(s_rad + sweep * i / n), cy + r * math.sin(s_rad + sweep * i / n)) for i in range(n + 1)]
            lines_for_poly.append(LineString(pts))
            mid = pts[len(pts) // 2]
            raw_prims.append((Primitive("arc", {"cx": cx, "cy": cy, "r": r, "start_deg": s_deg, "end_deg": e_deg}), mid))
        elif et == "LWPOLYLINE":
            pts = list(e.get_points("xyb"))
            n = len(pts)
            count = n if e.closed else n - 1
            for i in range(count):
                x1, y1, b = pts[i]
                x2, y2, _ = pts[(i + 1) % n]
                ed = _bulge_to_arc((float(x1), float(y1)), (float(x2), float(y2)), float(b))
                if ed["kind"] == "line":
                    lines_for_poly.append(LineString([(x1, y1), (x2, y2)]))
                    raw_prims.append((Primitive("line", {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)}), ((x1 + x2) / 2, (y1 + y2) / 2)))
                else:
                    s_deg = math.degrees(ed["a0"] if ed["ccw"] else ed["a1"]) % 360.0
                    e_deg = math.degrees(ed["a1"] if ed["ccw"] else ed["a0"]) % 360.0
                    sweep = ed["angle_rad"]
                    sign = 1.0 if ed["ccw"] else -1.0
                    steps = max(16, int(math.ceil(sweep / (math.pi / 36))))
                    apts = [(ed["cx"] + ed["r"] * math.cos(ed["a0"] + sign * sweep * k / steps), ed["cy"] + ed["r"] * math.sin(ed["a0"] + sign * sweep * k / steps)) for k in range(steps + 1)]
                    lines_for_poly.append(LineString(apts))
                    raw_prims.append((Primitive("arc", {"cx": ed["cx"], "cy": ed["cy"], "r": ed["r"], "start_deg": s_deg, "end_deg": e_deg}), apts[len(apts) // 2]))
        elif et in ("SPLINE", "ELLIPSE"):
            try:
                pts = [(float(p.x), float(p.y)) for p in e.flattening(1.0)]
                for i in range(len(pts) - 1):
                    if _dist(pts[i], pts[i + 1]) > 0.05:
                        lines_for_poly.append(LineString([pts[i], pts[i + 1]]))
                        raw_prims.append((Primitive("line", {"x1": pts[i][0], "y1": pts[i][1], "x2": pts[i + 1][0], "y2": pts[i + 1][1]}), ((pts[i][0] + pts[i + 1][0]) / 2, (pts[i][1] + pts[i + 1][1]) / 2)))
            except Exception:
                pass
        elif et == "CIRCLE":
            circles.append((float(e.dxf.center.x), float(e.dxf.center.y), float(e.dxf.radius)))

    polys: list[Polygon] = []
    if lines_for_poly:
        closed_lines = _close_micro_gaps(lines_for_poly, max_gap=2.0)
        u_lines = unary_union(closed_lines)
        polys = [p for p in polygonize(set_precision(u_lines, 0.05)) if p.area > 50.0]
        # Fallback snap (1.5mm) if hand-drawn AutoCAD contours had small T-junction/endpoint gaps
        polys_loose = [p for p in polygonize(set_precision(u_lines, 1.5)) if p.area > 50.0]
        if len(polys_loose) > len(polys):
            polys = polys_loose

    # Separate outer piece polygons from interior cutout polygons
    outer_polys: list[Polygon] = []
    for i, p in enumerate(polys):
        rep = p.representative_point()
        if not any(j != i and other.contains(rep) and other.area > p.area for j, other in enumerate(polys)):
            outer_polys.append(p)

    # Also treat standalone large CIRCLEs (not inside any outer_poly or larger circle) as outer pieces!
    outer_circles: list[tuple[float, float, float]] = []
    for i, (cx, cy, r) in enumerate(circles):
        if math.pi * r * r <= 50.0:
            continue
        pt = Point(cx, cy)
        in_poly = any(op.contains(pt) for op in outer_polys)
        in_larger_circle = any(
            j != i and r2 > r and math.hypot(cx - cx2, cy - cy2) + r <= r2 + 1.0
            for j, (cx2, cy2, r2) in enumerate(circles)
        )
        if not in_poly and not in_larger_circle:
            outer_circles.append((cx, cy, r))

    if not outer_polys and not outer_circles:
        raise GeometryError("هیچ قطعه بسته‌ای در فایل DXF پیدا نشد؛ لطفاً مطمئن شوید قطعات کاملاً بسته هستند.")

    results: list[dict[str, Any]] = []
    for poly in outer_polys:
        minx, miny, maxx, maxy = poly.bounds
        buf = poly.buffer(1.5)
        piece_prims: list[Primitive] = []
        for prim, mid in raw_prims:
            if buf.contains(Point(mid)):
                d = dict(prim.data)
                if prim.kind == "line":
                    d["x1"] -= minx
                    d["x2"] -= minx
                    d["y1"] -= miny
                    d["y2"] -= miny
                else:
                    d["cx"] -= minx
                    d["cy"] -= miny
                piece_prims.append(Primitive(prim.kind, d))

        piece_holes: list[tuple[float, float, float]] = []
        for cx, cy, r in circles:
            if poly.contains(Point(cx, cy)):
                piece_holes.append((cx - minx, cy - miny, round(2 * r, 2)))

        coords = [(x - minx, y - miny) for x, y in poly.exterior.coords]
        geom = PieceGeometry(
            primitives=piece_prims,
            holes=piece_holes,
            polygon_coords=coords,
            centerline_length_mm=round(poly.length / 2.0, 1),
            outer_length_mm=round(poly.length / 2.0, 1),
            width_mm=round(min(maxx - minx, maxy - miny), 1),
        )
        results.append({"code": f"P-{len(results) + 1}", "geom": geom, "area_mm2": round(poly.area, 1)})

    for cx, cy, r in outer_circles:
        minx, miny = cx - r, cy - r
        piece_prims = [Primitive("circle", {"cx": r, "cy": r, "r": r})]
        piece_holes = []
        for cx2, cy2, r2 in circles:
            if r2 < r and math.hypot(cx2 - cx, cy2 - cy) + r2 <= r + 1.0:
                piece_holes.append((cx2 - minx, cy2 - miny, round(2 * r2, 2)))
        coords = [(r + r * math.cos(2 * math.pi * k / 48), r + r * math.sin(2 * math.pi * k / 48)) for k in range(49)]
        geom = PieceGeometry(
            primitives=piece_prims,
            holes=piece_holes,
            polygon_coords=coords,
            centerline_length_mm=round(2 * math.pi * r, 1),
            outer_length_mm=round(2 * math.pi * r, 1),
            width_mm=round(2 * r, 1),
        )
        results.append({"code": f"P-{len(results) + 1}", "geom": geom, "area_mm2": round(math.pi * r * r, 1)})

    return results
