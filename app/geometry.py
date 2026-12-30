import math
from dataclasses import dataclass, field
from typing import Any

from shapely.geometry import Polygon


class GeometryError(ValueError):
    pass


@dataclass
class Primitive:
    kind: str  # "line" | "arc" | "circle"
    # For line: x1, y1, x2, y2
    # For arc: cx, cy, r, start_deg, end_deg (CCW from start_deg to end_deg)
    # For circle: cx, cy, r
    data: dict[str, float]


@dataclass
class DimensionLabel:
    text: str
    x: float
    y: float
    kind: str = "linear"  # "linear" | "arc" | "width"
    x1: float = 0.0
    y1: float = 0.0
    x2: float = 0.0
    y2: float = 0.0
    seg_idx: int = -1


@dataclass
class PieceGeometry:
    primitives: list[Primitive]
    holes: list[tuple[float, float, float]]  # (x, y, diameter_mm)
    polygon_coords: list[tuple[float, float]]
    centerline_length_mm: float
    outer_length_mm: float
    width_mm: float
    dimensions: list[DimensionLabel] = field(default_factory=list)
    hole_report: dict[str, Any] = field(default_factory=dict)
    cutouts: list[Primitive] = field(default_factory=list)
    label_pos: tuple[float, float, float] | None = None  # (x, y, angle_deg) near edge for fast laser numbering

    def to_shapely(self) -> Polygon:
        poly = Polygon(self.polygon_coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly


def _sample_arc(cx: float, cy: float, r: float, a0: float, a1: float, ccw: bool, steps: int = 36) -> list[tuple[float, float]]:
    if ccw:
        da = (a1 - a0) % (2 * math.pi)
        if da == 0 and abs(a1 - a0) > 1e-6:
            da = 2 * math.pi
    else:
        da = -((a0 - a1) % (2 * math.pi))
        if da == 0 and abs(a1 - a0) > 1e-6:
            da = -2 * math.pi
    n = max(16, int(math.ceil(abs(da) / (math.pi / 36))))
    pts = []
    for i in range(n + 1):
        ang = a0 + da * (i / n)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _point_and_tangent_along_path(path_segments: list[dict[str, Any]], dist: float) -> tuple[float, float, float]:
    acc = 0.0
    for seg in path_segments:
        seg_len = seg["length"]
        if dist <= acc + seg_len + 1e-6:
            local = max(0.0, min(seg_len, dist - acc))
            if seg["kind"] == "line":
                t = local / seg_len if seg_len > 0 else 0.0
                ang = math.atan2(seg["y2"] - seg["y1"], seg["x2"] - seg["x1"])
                return (
                    seg["x1"] + (seg["x2"] - seg["x1"]) * t,
                    seg["y1"] + (seg["y2"] - seg["y1"]) * t,
                    ang,
                )
            else:
                cx, cy, r = seg["cx"], seg["cy"], seg["r"]
                a0 = seg["a0"]
                sign = 1.0 if seg["ccw"] else -1.0
                ang = a0 + sign * (local / r)
                tan = ang + (math.pi / 2.0 if seg["ccw"] else -math.pi / 2.0)
                return (cx + r * math.cos(ang), cy + r * math.sin(ang), tan)
        acc += seg_len
    last = path_segments[-1]
    if last["kind"] == "line":
        ang = math.atan2(last["y2"] - last["y1"], last["x2"] - last["x1"])
        return (last["x2"], last["y2"], ang)
    ang = last["a1"]
    tan = ang + (math.pi / 2.0 if last["ccw"] else -math.pi / 2.0)
    return (last["cx"] + last["r"] * math.cos(ang), last["cy"] + last["r"] * math.sin(ang), tan)


def _point_along_centerline(path_segments: list[dict[str, Any]], dist: float) -> tuple[float, float]:
    x, y, _ = _point_and_tangent_along_path(path_segments, dist)
    return x, y


def _stamp_cutout_primitives(
    template_prims: list[dict[str, Any]],
    cx: float,
    cy: float,
    angle_rad: float,
    min_x: float,
    min_y: float,
) -> list[Primitive]:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    deg = math.degrees(angle_rad)
    out: list[Primitive] = []

    def tr(x: float, y: float) -> tuple[float, float]:
        return (x * c - y * s + cx - min_x, x * s + y * c + cy - min_y)

    for p in template_prims:
        k = p["kind"]
        d = p["data"]
        if k == "line":
            x1, y1 = tr(d["x1"], d["y1"])
            x2, y2 = tr(d["x2"], d["y2"])
            out.append(Primitive("line", {"x1": x1, "y1": y1, "x2": x2, "y2": y2}))
        elif k == "circle":
            tx, ty = tr(d["cx"], d["cy"])
            out.append(Primitive("circle", {"cx": tx, "cy": ty, "r": d["r"]}))
        elif k == "arc":
            tx, ty = tr(d["cx"], d["cy"])
            out.append(
                Primitive(
                    "arc",
                    {
                        "cx": tx,
                        "cy": ty,
                        "r": d["r"],
                        "start_deg": (d["start_deg"] + deg) % 360.0,
                        "end_deg": (d["end_deg"] + deg) % 360.0,
                    },
                )
            )
    return out


def _add_end_cap(
    primitives: list[Primitive],
    cx: float,
    cy: float,
    heading: float,
    half_w: float,
    is_start: bool,
    notch_diam: float,
) -> None:
    nx, ny = -math.sin(heading), math.cos(heading)
    p_left = (cx + nx * half_w, cy + ny * half_w)
    p_right = (cx - nx * half_w, cy - ny * half_w)

    if notch_diam <= 0.5 or notch_diam >= half_w * 1.8:
        primitives.append(Primitive("line", {"x1": p_right[0], "y1": p_right[1], "x2": p_left[0], "y2": p_left[1]}))
        return

    r = notch_diam / 2.0
    n_left = (cx + nx * r, cy + ny * r)
    n_right = (cx - nx * r, cy - ny * r)
    primitives.append(Primitive("line", {"x1": p_right[0], "y1": p_right[1], "x2": n_right[0], "y2": n_right[1]}))
    primitives.append(Primitive("line", {"x1": n_left[0], "y1": n_left[1], "x2": p_left[0], "y2": p_left[1]}))
    # Semicircle curving INWARD into the strip:
    # At start cap: inward is along +heading (from right normal to left normal CCW)
    # At end cap: inward is along -heading (from left normal to right normal CCW)
    a_right = math.degrees(heading - math.pi / 2.0) % 360.0
    a_left = math.degrees(heading + math.pi / 2.0) % 360.0
    if is_start:
        s_deg, e_deg = a_right, a_left
    else:
        s_deg, e_deg = a_left, a_right
    primitives.append(Primitive("arc", {"cx": cx, "cy": cy, "r": r, "start_deg": s_deg, "end_deg": e_deg}))


def compute_hole_positions(total_length: float, holes_cfg: dict[str, Any], is_closed: bool = False) -> tuple[list[float], dict[str, Any]]:
    if not holes_cfg or not holes_cfg.get("enabled", False):
        return [], {"enabled": False, "count": 0, "needs_confirmation": False}

    diameter = float(holes_cfg.get("diameter_mm", 4.0))
    edge_offset = float(holes_cfg.get("edge_offset_mm", 50.0))
    spacing = float(holes_cfg.get("custom_spacing_mm") or holes_cfg.get("spacing_mm", 200.0))
    mode = holes_cfg.get("spacing_mode", "ask")  # "ask" | "symmetric" | "exact"

    if spacing <= 0:
        raise GeometryError("فاصله بین پیچ‌ها باید بزرگ‌تر از صفر باشد.")
    if diameter <= 0:
        raise GeometryError("قطر سوراخ پیچ باید بزرگ‌تر از صفر باشد.")

    if is_closed:
        ratio = total_length / spacing
        nearest_n = max(2, round(ratio))
        remainder = abs(total_length - nearest_n * spacing)
        is_exact = remainder <= 0.5
        suggested_spacing = round(total_length / nearest_n, 2)
        if mode == "exact":
            n = max(1, int(total_length // spacing))
            dists = [i * spacing for i in range(n)]
            actual_spacing = spacing
        else:
            dists = [i * (total_length / nearest_n) for i in range(nearest_n)]
            actual_spacing = suggested_spacing
        return dists, {
            "enabled": True,
            "diameter_mm": diameter,
            "count": len(dists),
            "usable_length_mm": round(total_length, 2),
            "requested_spacing_mm": spacing,
            "actual_spacing_mm": round(actual_spacing, 2),
            "suggested_spacing_mm": suggested_spacing,
            "suggested_count": nearest_n,
            "needs_confirmation": (not is_exact) and (mode == "ask"),
            "message": (
                ""
                if is_exact
                else f"محیط کل ({round(total_length, 1)}mm) مضرب دقیق {spacing}mm نیست. پیشنهاد متقارن: {nearest_n} سوراخ با فاصله {suggested_spacing}mm."
            ),
        }

    usable = total_length - 2.0 * edge_offset
    if usable < -1e-6:
        if total_length >= diameter * 3:
            return [total_length / 2.0], {
                "enabled": True,
                "diameter_mm": diameter,
                "count": 1,
                "usable_length_mm": 0.0,
                "requested_spacing_mm": spacing,
                "actual_spacing_mm": 0.0,
                "suggested_spacing_mm": 0.0,
                "suggested_count": 1,
                "needs_confirmation": True,
                "message": f"طول قطعه ({round(total_length, 1)}mm) برای فاصله از لبه {edge_offset}mm کوتاه است؛ فقط ۱ سوراخ در مرکز قرار گرفت.",
            }
        return [], {
            "enabled": True,
            "diameter_mm": diameter,
            "count": 0,
            "usable_length_mm": 0.0,
            "requested_spacing_mm": spacing,
            "actual_spacing_mm": 0.0,
            "suggested_spacing_mm": 0.0,
            "suggested_count": 0,
            "needs_confirmation": True,
            "message": "طول قطعه برای سوراخ‌کاری کافی نیست.",
        }

    if usable <= 1e-6:
        return [edge_offset], {
            "enabled": True,
            "diameter_mm": diameter,
            "count": 1,
            "usable_length_mm": 0.0,
            "requested_spacing_mm": spacing,
            "actual_spacing_mm": 0.0,
            "suggested_spacing_mm": 0.0,
            "suggested_count": 1,
            "needs_confirmation": False,
            "message": "",
        }

    ratio = usable / spacing
    nearest_intervals = max(1, round(ratio))
    remainder = abs(usable - nearest_intervals * spacing)
    is_exact = remainder <= 0.5
    suggested_spacing = round(usable / nearest_intervals, 2)
    suggested_count = nearest_intervals + 1

    if mode == "exact":
        dists = []
        d = edge_offset
        while d <= total_length - edge_offset + 0.01:
            dists.append(d)
            d += spacing
        actual_spacing = spacing
    else:
        step = usable / nearest_intervals
        dists = [edge_offset + i * step for i in range(nearest_intervals + 1)]
        actual_spacing = suggested_spacing

    return dists, {
        "enabled": True,
        "diameter_mm": diameter,
        "edge_offset_mm": edge_offset,
        "count": len(dists),
        "usable_length_mm": round(usable, 2),
        "requested_spacing_mm": spacing,
        "actual_spacing_mm": round(actual_spacing, 2),
        "suggested_spacing_mm": suggested_spacing,
        "suggested_count": suggested_count,
        "needs_confirmation": (not is_exact) and (mode == "ask"),
        "message": (
            ""
            if is_exact
            else f"طول مفید ({round(usable, 1)}mm) مضرب دقیق {spacing}mm نیست. پیشنهاد متقارن: {suggested_count} سوراخ با فاصله {suggested_spacing}mm."
        ),
    }


def _compute_cutout_dists(total_len: float, cutout_cfg: dict[str, Any]) -> list[float]:
    if not cutout_cfg or not cutout_cfg.get("enabled") or not cutout_cfg.get("primitives"):
        return []
    c_edge = float(cutout_cfg.get("edge_offset_mm", 150.0))
    c_count = int(cutout_cfg.get("count", 0))
    c_spacing = float(cutout_cfg.get("spacing_mm", 0.0))
    if c_count == 1:
        return [total_len / 2.0]
    if c_count > 1:
        usable_c = max(0.0, total_len - 2.0 * c_edge)
        if usable_c <= 1.0:
            return [total_len / 2.0]
        step = usable_c / (c_count - 1)
        return [c_edge + i * step for i in range(c_count)]
    if c_spacing > 0:
        usable_c = total_len - 2.0 * c_edge
        if usable_c <= 0:
            return [total_len / 2.0]
        n_int = max(1, round(usable_c / c_spacing))
        step = usable_c / n_int
        return [c_edge + i * step for i in range(n_int + 1)]
    return []


def _build_open_chain(
    segments: list[dict[str, Any]],
    width_mm: float,
    holes_cfg: dict[str, Any],
    start_notch_diam: float = 0.0,
    end_notch_diam: float = 0.0,
    slice_window: dict[str, Any] | None = None,
) -> PieceGeometry:
    if not segments:
        raise GeometryError("حداقل یک بخش (خط مستقیم یا قوس) برای طراحی لازم است.")
    if width_mm <= 0:
        raise GeometryError("عرض تسمه باید بزرگ‌تر از صفر باشد.")

    half_w = width_mm / 2.0
    x, y = 0.0, 0.0
    heading = 0.0  # radians

    primitives: list[Primitive] = []
    left_poly: list[tuple[float, float]] = []
    right_poly: list[tuple[float, float]] = []
    center_path: list[dict[str, Any]] = []
    left_hole_path: list[dict[str, Any]] = []
    right_hole_path: list[dict[str, Any]] = []
    dims: list[DimensionLabel] = []

    h_enabled = bool((holes_cfg or {}).get("enabled", False))
    h_layout = (holes_cfg or {}).get("hole_layout", "both_edges")
    h_diam = float((holes_cfg or {}).get("diameter_mm", 4.0))
    side_inset = float((holes_cfg or {}).get("side_inset_mm", 5.0))
    if h_enabled and h_layout == "both_edges":
        if side_inset < h_diam / 2.0 + 0.5:
            raise GeometryError(f"فاصله پیچ از لبه کناری ({side_inset}mm) برای قطر سوراخ {h_diam}mm خیلی کم است.")
        if side_inset >= half_w - 0.5:
            raise GeometryError(f"فاصله پیچ از لبه کناری ({side_inset}mm) باید کمتر از نصف عرض تسمه ({half_w}mm) باشد.")
    lateral = max(0.0, half_w - side_inset)

    total_center_len = 0.0
    total_outer_len = 0.0
    total_left_hole_len = 0.0
    total_right_hole_len = 0.0

    # Start cap coordinates
    nx0, ny0 = -math.sin(heading), math.cos(heading)
    start_left = (x + nx0 * half_w, y + ny0 * half_w)
    start_right = (x - nx0 * half_w, y - ny0 * half_w)
    _add_end_cap(primitives, x, y, heading, half_w, is_start=True, notch_diam=start_notch_diam)
    # Width dimension at start cap
    dims.append(
        DimensionLabel(
            text=f"{round(width_mm, 1):g}",
            x=(start_left[0] + start_right[0]) / 2 - math.cos(heading) * 35,
            y=(start_left[1] + start_right[1]) / 2 - math.sin(heading) * 35,
            kind="width",
            x1=start_left[0],
            y1=start_left[1],
            x2=start_right[0],
            y2=start_right[1],
        )
    )

    for idx, seg in enumerate(segments):
        stype = seg.get("type", "line")
        if stype == "line":
            length = float(seg.get("length_mm", 0))
            if length <= 0:
                raise GeometryError(f"طول خط در بخش {idx + 1} باید بزرگ‌تر از صفر باشد.")
            dx, dy = math.cos(heading), math.sin(heading)
            nx, ny = -dy, dx
            x2, y2 = x + dx * length, y + dy * length

            lx1, ly1 = x + nx * half_w, y + ny * half_w
            lx2, ly2 = x2 + nx * half_w, y2 + ny * half_w
            rx1, ry1 = x - nx * half_w, y - ny * half_w
            rx2, ry2 = x2 - nx * half_w, y2 - ny * half_w

            primitives.append(Primitive("line", {"x1": lx1, "y1": ly1, "x2": lx2, "y2": ly2}))
            primitives.append(Primitive("line", {"x1": rx1, "y1": ry1, "x2": rx2, "y2": ry2}))

            if not left_poly:
                left_poly.append((lx1, ly1))
            left_poly.append((lx2, ly2))
            if not right_poly:
                right_poly.append((rx1, ry1))
            right_poly.append((rx2, ry2))

            center_path.append({"kind": "line", "x1": x, "y1": y, "x2": x2, "y2": y2, "length": length})
            left_hole_path.append({"kind": "line", "x1": x + nx * lateral, "y1": y + ny * lateral, "x2": x2 + nx * lateral, "y2": y2 + ny * lateral, "length": length})
            right_hole_path.append({"kind": "line", "x1": x - nx * lateral, "y1": y - ny * lateral, "x2": x2 - nx * lateral, "y2": y2 - ny * lateral, "length": length})
            total_center_len += length
            total_outer_len += length
            total_left_hole_len += length
            total_right_hole_len += length

            # Dimension label outside left edge
            mx, my = (lx1 + lx2) / 2 + nx * 28, (ly1 + ly2) / 2 + ny * 28
            dims.append(DimensionLabel(text=f"{round(length, 1):g}", x=mx, y=my, kind="linear", x1=lx1, y1=ly1, x2=lx2, y2=ly2, seg_idx=idx))
            x, y = x2, y2

        elif stype == "arc":
            angle_deg = float(seg.get("angle_deg", 0))
            if angle_deg <= 0 or angle_deg > 359.9:
                raise GeometryError(f"زاویه قوس در بخش {idx + 1} باید بین ۱ تا ۳۵۹ درجه باشد.")
            angle_rad = math.radians(angle_deg)
            direction = seg.get("direction", "left")
            ccw = direction != "right"
            arc_ref = seg.get("arc_ref", "center")

            if seg.get("radius_mm") and float(seg["radius_mm"]) > 0:
                r_ref = float(seg["radius_mm"])
            elif seg.get("arc_length_mm") and float(seg["arc_length_mm"]) > 0:
                r_ref = float(seg["arc_length_mm"]) / angle_rad
            else:
                raise GeometryError(f"در بخش قوس {idx + 1} باید طول قوس یا شعاع مشخص شود.")

            if arc_ref == "outer":
                r_center = r_ref - half_w
            elif arc_ref == "inner":
                r_center = r_ref + half_w
            else:
                r_center = r_ref

            r_inner = r_center - half_w
            r_outer = r_center + half_w
            if r_inner < 1.0:
                raise GeometryError(
                    f"قوس بخش {idx + 1} خیلی تند است: با عرض تسمه {width_mm}mm، شعاع داخلی ({round(r_inner, 1)}mm) غیرقابل ساخت است."
                )

            nx, ny = -math.sin(heading), math.cos(heading)
            if ccw:
                cx, cy = x + nx * r_center, y + ny * r_center
                a0 = heading - math.pi / 2.0
                a1 = a0 + angle_rad
                r_left, r_right = r_inner, r_outer
                new_heading = heading + angle_rad
            else:
                cx, cy = x - nx * r_center, y - ny * r_center
                a0 = heading + math.pi / 2.0
                a1 = a0 - angle_rad
                r_left, r_right = r_outer, r_inner
                new_heading = heading - angle_rad

            # DXF/CAD arcs are always stored CCW from start_deg to end_deg
            if ccw:
                s_deg = math.degrees(a0) % 360.0
                e_deg = math.degrees(a1) % 360.0
            else:
                s_deg = math.degrees(a1) % 360.0
                e_deg = math.degrees(a0) % 360.0

            primitives.append(Primitive("arc", {"cx": cx, "cy": cy, "r": r_outer, "start_deg": s_deg, "end_deg": e_deg}))
            primitives.append(Primitive("arc", {"cx": cx, "cy": cy, "r": r_inner, "start_deg": s_deg, "end_deg": e_deg}))

            l_pts = _sample_arc(cx, cy, r_left, a0, a1, ccw)
            r_pts = _sample_arc(cx, cy, r_right, a0, a1, ccw)
            if left_poly:
                l_pts = l_pts[1:]
            if right_poly:
                r_pts = r_pts[1:]
            left_poly.extend(l_pts)
            right_poly.extend(r_pts)

            arc_center_len = r_center * angle_rad
            arc_outer_len = r_outer * angle_rad
            r_lh = (r_inner + side_inset) if ccw else (r_outer - side_inset)
            r_rh = (r_outer - side_inset) if ccw else (r_inner + side_inset)
            lh_len = r_lh * angle_rad
            rh_len = r_rh * angle_rad
            center_path.append(
                {"kind": "arc", "cx": cx, "cy": cy, "r": r_center, "a0": a0, "a1": a1, "ccw": ccw, "length": arc_center_len}
            )
            left_hole_path.append(
                {"kind": "arc", "cx": cx, "cy": cy, "r": r_lh, "a0": a0, "a1": a1, "ccw": ccw, "length": lh_len}
            )
            right_hole_path.append(
                {"kind": "arc", "cx": cx, "cy": cy, "r": r_rh, "a0": a0, "a1": a1, "ccw": ccw, "length": rh_len}
            )
            total_center_len += arc_center_len
            total_outer_len += arc_outer_len
            total_left_hole_len += lh_len
            total_right_hole_len += rh_len

            mid_ang = (a0 + a1) / 2.0
            dim_r = r_outer + 38.0
            dims.append(
                DimensionLabel(
                    text=f"ARC {round(arc_outer_len, 1):g} ({round(angle_deg, 1):g}°)",
                    x=cx + dim_r * math.cos(mid_ang),
                    y=cy + dim_r * math.sin(mid_ang),
                    kind="arc",
                    seg_idx=idx,
                )
            )

            x = cx + r_center * math.cos(a1)
            y = cy + r_center * math.sin(a1)
            heading = new_heading
        else:
            raise GeometryError(f"نوع بخش ناشناخته: {stype}")

    # End cap
    _add_end_cap(primitives, x, y, heading, half_w, is_start=False, notch_diam=end_notch_diam)

    poly_coords = left_poly + list(reversed(right_poly))
    if poly_coords[0] != poly_coords[-1]:
        poly_coords.append(poly_coords[0])

    # Normalize so min_x = 0, min_y = 0
    min_x = min(p[0] for p in poly_coords)
    min_y = min(p[1] for p in poly_coords)

    # Compute screw holes (when slice_window is set, slice exact holes from the original unsplit drawing!)
    holes = []
    if slice_window is not None:
        b0 = float(slice_window["b0"])
        b1 = float(slice_window["b1"])
        orig_total = float(slice_window["orig_total"])
        start_allow = float(slice_window.get("start_allowance", 0.0))
        is_first = bool(slice_window.get("is_first", False))
        is_last = bool(slice_window.get("is_last", False))
        lo_bound = b0 - 0.5 if is_first else b0 + max(4.0, h_diam)
        hi_bound = b1 + 0.5 if is_last else b1 - max(4.0, h_diam)

        orig_dists, hole_report = compute_hole_positions(orig_total, holes_cfg, is_closed=False)
        kept = [d for d in orig_dists if lo_bound <= d <= hi_bound]
        if h_enabled and h_layout == "both_edges":
            l_ratio = total_left_hole_len / max(1e-6, total_center_len)
            r_ratio = total_right_hole_len / max(1e-6, total_center_len)
            for d in kept:
                loc = (d - b0) + start_allow
                lx, ly = _point_along_centerline(left_hole_path, loc * l_ratio)
                rx, ry = _point_along_centerline(right_hole_path, loc * r_ratio)
                holes.append((lx - min_x, ly - min_y, h_diam))
                holes.append((rx - min_x, ry - min_y, h_diam))
            hole_report["layout"] = "both_edges"
            hole_report["count"] = len(holes)
        else:
            for d in kept:
                loc = (d - b0) + start_allow
                hx, hy = _point_along_centerline(center_path, loc)
                holes.append((hx - min_x, hy - min_y, h_diam))
            hole_report["layout"] = "centerline"
            hole_report["count"] = len(holes)
    elif h_enabled and h_layout == "both_edges":
        l_dists, l_rep = compute_hole_positions(total_left_hole_len, holes_cfg, is_closed=False)
        r_dists, r_rep = compute_hole_positions(total_right_hole_len, holes_cfg, is_closed=False)
        for d in l_dists:
            hx, hy = _point_along_centerline(left_hole_path, d)
            holes.append((hx - min_x, hy - min_y, h_diam))
        for d in r_dists:
            hx, hy = _point_along_centerline(right_hole_path, d)
            holes.append((hx - min_x, hy - min_y, h_diam))

        primary = r_rep if total_right_hole_len >= total_left_hole_len else l_rep
        needs_conf = bool(l_rep.get("needs_confirmation") or r_rep.get("needs_confirmation"))
        msg = ""
        if needs_conf:
            msg = (
                f"طول لبه‌ها مضرب دقیق {primary['requested_spacing_mm']}mm نیست. "
                f"پیشنهاد متقارن — لبه اول: {l_rep['suggested_count']} پیچ ({l_rep['suggested_spacing_mm']}mm) | "
                f"لبه مقابل: {r_rep['suggested_count']} پیچ ({r_rep['suggested_spacing_mm']}mm)."
            )
        hole_report = {
            **primary,
            "layout": "both_edges",
            "side_inset_mm": side_inset,
            "count": len(holes),
            "left_count": len(l_dists),
            "right_count": len(r_dists),
            "left_spacing_mm": l_rep.get("actual_spacing_mm", 0),
            "right_spacing_mm": r_rep.get("actual_spacing_mm", 0),
            "needs_confirmation": needs_conf,
            "message": msg,
        }
    else:
        hole_dists, hole_report = compute_hole_positions(total_center_len, holes_cfg, is_closed=False)
        hole_report["layout"] = "centerline"
        for d in hole_dists:
            hx, hy = _point_along_centerline(center_path, d)
            holes.append((hx - min_x, hy - min_y, h_diam))

    # Custom suspension cutouts stamped along centerline (never duplicated across split pieces!)
    cutout_prims: list[Primitive] = []
    cutout_cfg = (holes_cfg or {}).get("cutout") or {}
    if cutout_cfg.get("enabled") and cutout_cfg.get("primitives"):
        c_prims = cutout_cfg["primitives"]
        if slice_window is not None:
            b0 = float(slice_window["b0"])
            b1 = float(slice_window["b1"])
            orig_total = float(slice_window["orig_total"])
            start_allow = float(slice_window.get("start_allowance", 0.0))
            is_first = bool(slice_window.get("is_first", False))
            is_last = bool(slice_window.get("is_last", False))
            lo_c = b0 - 0.5 if is_first else b0 + 2.0
            hi_c = b1 + 0.5 if is_last else b1 - 2.0
            orig_c_dists = _compute_cutout_dists(orig_total, cutout_cfg)
            c_dists = [(cd - b0) + start_allow for cd in orig_c_dists if lo_c <= cd <= hi_c]
        else:
            c_dists = _compute_cutout_dists(total_center_len, cutout_cfg)
        for cd in c_dists:
            px, py, tang = _point_and_tangent_along_path(center_path, cd)
            cutout_prims.extend(_stamp_cutout_primitives(c_prims, px, py, tang, min_x, min_y))
        hole_report["cutout_count"] = len(c_dists)

    shifted_prims = []
    for p in primitives:
        d = dict(p.data)
        if p.kind == "line":
            d["x1"] -= min_x
            d["x2"] -= min_x
            d["y1"] -= min_y
            d["y2"] -= min_y
        else:
            d["cx"] -= min_x
            d["cy"] -= min_y
        shifted_prims.append(Primitive(p.kind, d))

    shifted_dims = [
        DimensionLabel(
            text=dm.text,
            x=dm.x - min_x,
            y=dm.y - min_y,
            kind=dm.kind,
            x1=dm.x1 - min_x,
            y1=dm.y1 - min_y,
            x2=dm.x2 - min_x,
            y2=dm.y2 - min_y,
            seg_idx=dm.seg_idx,
        )
        for dm in dims
    ]
    shifted_poly = [(px - min_x, py - min_y) for px, py in poly_coords]

    # Place fast laser-engraving number near the joint/start edge (inset 16mm along centerline)
    lbl_dist = min(16.0, total_center_len / 2.0)
    if end_notch_diam > 0 and start_notch_diam <= 0:
        lbl_dist = max(total_center_len - 16.0, total_center_len / 2.0)
    lx, ly, l_tan = _point_and_tangent_along_path(center_path, lbl_dist)
    label_pos = (round(lx - min_x, 2), round(ly - min_y, 2), round(math.degrees(l_tan), 1))

    return PieceGeometry(
        primitives=shifted_prims,
        holes=holes,
        polygon_coords=shifted_poly,
        centerline_length_mm=round(total_center_len, 2),
        outer_length_mm=round(total_outer_len, 2),
        width_mm=width_mm,
        dimensions=shifted_dims,
        hole_report=hole_report,
        cutouts=cutout_prims,
        label_pos=label_pos,
    )


def build_geometry(spec: dict[str, Any], width_mm: float, holes_cfg: dict[str, Any]) -> PieceGeometry:
    """
    Build a single cuttable piece geometry from a spec.
    Closed shapes (ring, stadium, rounded_rect) are converted into a single cuttable segment
    based on `splits` (with `piece_multiplier` returned in metadata via `get_spec_multiplier`).
    """
    shape = spec.get("shape", "chain")

    if shape == "chain":
        return _build_open_chain(
            spec.get("segments", []),
            width_mm,
            holes_cfg,
            start_notch_diam=float(spec.get("start_notch_diam", 0.0)),
            end_notch_diam=float(spec.get("end_notch_diam", 0.0)),
            slice_window=spec.get("slice_window"),
        )

    if shape == "ring":
        diam = float(spec.get("diameter_mm", 600))
        d_ref = spec.get("diameter_ref", "outer")
        splits = max(1, int(spec.get("splits", 4)))
        if splits == 1:
            # 359.5 deg almost-closed ring or 2 halves; for laser cutting a full ring, use two circles
            r_outer = diam / 2.0 if d_ref == "outer" else (diam / 2.0 + width_mm / 2.0 if d_ref == "center" else diam / 2.0 + width_mm)
            r_inner = r_outer - width_mm
            if r_inner < 1.0:
                raise GeometryError("قطر رینگ نسبت به عرض تسمه خیلی کوچک است.")
            r_center = (r_outer + r_inner) / 2.0
            cx, cy = r_outer, r_outer
            prims = [
                Primitive("circle", {"cx": cx, "cy": cy, "r": r_outer}),
                Primitive("circle", {"cx": cx, "cy": cy, "r": r_inner}),
            ]
            poly_pts = _sample_arc(cx, cy, r_outer, 0, 2 * math.pi, True, steps=72)
            circumference = 2 * math.pi * r_center
            hd = float((holes_cfg or {}).get("diameter_mm", 4.0))
            h_layout = (holes_cfg or {}).get("hole_layout", "both_edges")
            side_inset = float((holes_cfg or {}).get("side_inset_mm", 5.0))
            if (holes_cfg or {}).get("enabled", False) and h_layout == "both_edges":
                r_in_h = r_inner + side_inset
                r_out_h = r_outer - side_inset
                in_dists, in_rep = compute_hole_positions(2 * math.pi * r_in_h, holes_cfg, is_closed=True)
                out_dists, out_rep = compute_hole_positions(2 * math.pi * r_out_h, holes_cfg, is_closed=True)
                holes = [
                    (cx + r_in_h * math.cos(d / r_in_h), cy + r_in_h * math.sin(d / r_in_h), hd) for d in in_dists
                ] + [
                    (cx + r_out_h * math.cos(d / r_out_h), cy + r_out_h * math.sin(d / r_out_h), hd) for d in out_dists
                ]
                hole_report = {
                    **out_rep,
                    "layout": "both_edges",
                    "side_inset_mm": side_inset,
                    "count": len(holes),
                    "left_count": len(in_dists),
                    "right_count": len(out_dists),
                    "needs_confirmation": bool(in_rep.get("needs_confirmation") or out_rep.get("needs_confirmation")),
                }
            else:
                hole_dists, hole_report = compute_hole_positions(circumference, holes_cfg, is_closed=True)
                hole_report["layout"] = "centerline"
                holes = [(cx + r_center * math.cos(d / r_center), cy + r_center * math.sin(d / r_center), hd) for d in hole_dists]
            dims = [
                DimensionLabel(text=f"Ø{round(2 * r_outer, 1):g}", x=cx, y=2 * r_outer + 35, kind="arc"),
                DimensionLabel(text=f"{round(width_mm, 1):g}", x=2 * r_outer + 30, y=cy, kind="width"),
            ]
            return PieceGeometry(
                primitives=prims,
                holes=holes,
                polygon_coords=poly_pts,
                centerline_length_mm=round(circumference, 2),
                outer_length_mm=round(2 * math.pi * r_outer, 2),
                width_mm=width_mm,
                dimensions=dims,
                hole_report=hole_report,
            )
        angle = 360.0 / splits
        segs = [{"type": "arc", "angle_deg": angle, "radius_mm": diam / 2.0, "direction": "left", "arc_ref": d_ref}]
        return _build_open_chain(segs, width_mm, holes_cfg)

    if shape == "stadium":
        length = float(spec.get("length_mm", 1000))
        height = float(spec.get("width_mm", 400))
        straight = max(10.0, length - height)
        r_outer = height / 2.0
        half_s = straight / 2.0
        # Split into 2 symmetric U-halves
        segs = [
            {"type": "line", "length_mm": half_s},
            {"type": "arc", "angle_deg": 180.0, "radius_mm": r_outer, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": half_s},
        ]
        return _build_open_chain(segs, width_mm, holes_cfg)

    if shape == "rounded_rect":
        length = float(spec.get("length_mm", 900))
        height = float(spec.get("height_mm", 900))
        cr = float(spec.get("corner_radius_mm", 250))
        leg_x = max(10.0, (length - 2 * cr) / 2.0)
        leg_y = max(10.0, (height - 2 * cr) / 2.0)
        # 4 identical L-corner pieces (just like user's sample PDF)
        segs = [
            {"type": "line", "length_mm": leg_x},
            {"type": "arc", "angle_deg": 90.0, "radius_mm": cr, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": leg_y},
        ]
        return _build_open_chain(segs, width_mm, holes_cfg)

    raise GeometryError(f"شکل ناشناخته: {shape}")


def get_spec_splits(spec: dict[str, Any]) -> int:
    shape = spec.get("shape", "chain")
    if shape == "ring":
        return max(1, int(spec.get("splits", 4)))
    if shape == "stadium":
        return 2
    if shape == "rounded_rect":
        return 4
    return 1


def _segment_center_length(seg: dict[str, Any], width_mm: float) -> float:
    if seg.get("type", "line") == "line":
        return float(seg.get("length_mm", 0))
    ang_rad = math.radians(float(seg.get("angle_deg", 0)))
    arc_ref = seg.get("arc_ref", "center")
    half_w = width_mm / 2.0
    if seg.get("radius_mm") and float(seg["radius_mm"]) > 0:
        r_ref = float(seg["radius_mm"])
    else:
        r_ref = float(seg.get("arc_length_mm", 0)) / ang_rad
    r_c = r_ref - half_w if arc_ref == "outer" else (r_ref + half_w if arc_ref == "inner" else r_ref)
    return r_c * ang_rad


def _slice_segment(seg: dict[str, Any], frac0: float, frac1: float, width_mm: float) -> dict[str, Any]:
    span = max(1e-4, frac1 - frac0)
    if seg.get("type", "line") == "line":
        return {"type": "line", "length_mm": round(float(seg["length_mm"]) * span, 2)}
    new_seg = dict(seg)
    new_seg["angle_deg"] = round(float(seg["angle_deg"]) * span, 3)
    if new_seg.get("arc_length_mm") and not new_seg.get("radius_mm"):
        new_seg["arc_length_mm"] = round(float(seg["arc_length_mm"]) * span, 2)
    return new_seg


def piece_mrr_dims(geom: PieceGeometry) -> tuple[float, float]:
    """Return (longest_dim, shortest_dim) of the piece's minimum rotated rectangle."""
    poly = geom.to_shapely()
    try:
        coords = list(poly.minimum_rotated_rectangle.exterior.coords)
        if len(coords) >= 4:
            l1 = math.hypot(coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            l2 = math.hypot(coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            return (max(l1, l2), min(l1, l2))
    except Exception:
        pass
    minx, miny, maxx, maxy = poly.bounds
    return (max(maxx - minx, maxy - miny), min(maxx - minx, maxy - miny))


def _extract_chain_segments(spec: dict[str, Any]) -> list[dict[str, Any]]:
    shape = spec.get("shape", "chain")
    if shape == "chain":
        return list(spec.get("segments", []))
    if shape == "ring":
        diam = float(spec.get("diameter_mm", 600))
        d_ref = spec.get("diameter_ref", "outer")
        base_splits = max(1, int(spec.get("splits", 4)))
        return [{"type": "arc", "angle_deg": 360.0 / base_splits, "radius_mm": diam / 2.0, "direction": "left", "arc_ref": d_ref}]
    if shape == "stadium":
        length = float(spec.get("length_mm", 1000))
        height = float(spec.get("width_mm", 400))
        half_s = max(10.0, (length - height) / 2.0)
        return [
            {"type": "line", "length_mm": half_s},
            {"type": "arc", "angle_deg": 180.0, "radius_mm": height / 2.0, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": half_s},
        ]
    if shape == "rounded_rect":
        length = float(spec.get("length_mm", 900))
        height = float(spec.get("height_mm", 900))
        cr = float(spec.get("corner_radius_mm", 250))
        return [
            {"type": "line", "length_mm": max(10.0, (length - 2 * cr) / 2.0)},
            {"type": "arc", "angle_deg": 90.0, "radius_mm": cr, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": max(10.0, (height - 2 * cr) / 2.0)},
        ]
    return []


def _slice_chain_interval(
    segs: list[dict[str, Any]],
    intervals: list[tuple[float, float, bool, int]],
    b0: float,
    b1: float,
    is_first: bool,
    is_last: bool,
    width_mm: float,
    joint_allowance_mm: float,
    joint_notch_diam_mm: float,
    orig_total: float | None = None,
) -> dict[str, Any]:
    sub_segs: list[dict[str, Any]] = []
    for s0, s1, _is_line, i in intervals:
        ov0 = max(b0, s0)
        ov1 = min(b1, s1)
        if ov1 - ov0 > 0.5:
            f0 = (ov0 - s0) / (s1 - s0)
            f1 = (ov1 - s0) / (s1 - s0)
            sub_segs.append(_slice_segment(segs[i], f0, f1, width_mm))

    if joint_allowance_mm > 0 and sub_segs:
        if not is_first:
            if sub_segs[0]["type"] == "line":
                sub_segs[0]["length_mm"] = round(sub_segs[0]["length_mm"] + joint_allowance_mm, 2)
            else:
                sub_segs.insert(0, {"type": "line", "length_mm": round(joint_allowance_mm, 2)})
        if not is_last:
            if sub_segs[-1]["type"] == "line":
                sub_segs[-1]["length_mm"] = round(sub_segs[-1]["length_mm"] + joint_allowance_mm, 2)
            else:
                sub_segs.append({"type": "line", "length_mm": round(joint_allowance_mm, 2)})

    out: dict[str, Any] = {
        "shape": "chain",
        "segments": sub_segs,
        "start_notch_diam": joint_notch_diam_mm if not is_first else 0.0,
        "end_notch_diam": joint_notch_diam_mm if not is_last else 0.0,
    }
    if orig_total is not None:
        out["slice_window"] = {
            "b0": round(b0, 3),
            "b1": round(b1, 3),
            "orig_total": round(orig_total, 3),
            "start_allowance": round(joint_allowance_mm, 3) if not is_first else 0.0,
            "is_first": is_first,
            "is_last": is_last,
        }
    return out


def _nudge_away_from_features(cut_d: float, avoid_dists: list[float], min_d: float, max_d: float, clearance: float = 22.0) -> float:
    """If a cut lands right on a hanger cutout or screw hole, shift it cleanly to the nearest safe spot."""
    if not avoid_dists:
        return cut_d
    if all(abs(cut_d - a) >= clearance for a in avoid_dists):
        return cut_d
    for delta in (clearance, -clearance, clearance * 1.6, -clearance * 1.6, clearance * 2.2, -clearance * 2.2):
        cand = cut_d + delta
        if min_d <= cand <= max_d and all(abs(cand - a) >= clearance * 0.85 for a in avoid_dists):
            return cand
    return cut_d


def _collect_avoid_dists(total_len: float, holes_cfg: dict[str, Any] | None) -> list[float]:
    if not holes_cfg:
        return []
    avoid: list[float] = []
    cutout_cfg = holes_cfg.get("cutout") or {}
    avoid.extend(_compute_cutout_dists(total_len, cutout_cfg))
    if holes_cfg.get("enabled"):
        try:
            h_dists, _ = compute_hole_positions(total_len, holes_cfg, is_closed=False)
            avoid.extend(h_dists)
        except Exception:
            pass
    return avoid


def split_spec_adaptive(
    spec: dict[str, Any],
    width_mm: float,
    zone_w: float,
    zone_h: float,
    gap_mm: float = 4.0,
    prefer_straight: bool = True,
    joint_allowance_mm: float = 0.0,
    joint_notch_diam_mm: float = 0.0,
    max_curve_height_mm: float | None = None,
    holes_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Adaptively split a drawing into variable-length sub-pieces based on local curvature and sheet dimensions.
    Straight/gentle sections become longer flat pieces; tight bends become shorter pieces so every part
    is guaranteed to fit in the sheet zone with minimal nesting waste.
    """
    segs = _extract_chain_segments(spec)
    if not segs:
        return [spec]

    seg_lens = [_segment_center_length(s, width_mm) for s in segs]
    total_len = sum(seg_lens)
    if total_len <= 10.0:
        return [spec]

    safe_long = max(zone_w, zone_h) - gap_mm - 12.0
    safe_short = min(zone_w, zone_h) - gap_mm - 12.0
    if safe_long <= width_mm + 10.0 or safe_short <= width_mm + 10.0:
        raise GeometryError("ابعاد ورق برای این عرض تسمه خیلی کوچک است.")

    # Keep curved pieces compact in height so they stack tightly on the sheet (not huge U-shapes)
    target_h = min(safe_short, max_curve_height_mm if max_curve_height_mm else max(width_mm * 3.5, min(360.0, safe_short * 0.45)))

    intervals = []
    acc = 0.0
    for i, (s, sl) in enumerate(zip(segs, seg_lens)):
        intervals.append((acc, acc + sl, s.get("type", "line") == "line", i))
        acc += sl

    def _fits_interval(b0: float, b1: float, h_limit: float) -> bool:
        sub = _slice_chain_interval(segs, intervals, b0, b1, b0 <= 0.5, b1 >= total_len - 0.5, width_mm, joint_allowance_mm, 0.0)
        if not sub["segments"]:
            return False
        g = build_geometry(sub, width_mm, {"enabled": False})
        ml, ms = piece_mrr_dims(g)
        return ml <= safe_long and ms <= h_limit

    # If the whole piece already fits flat and comfortably, keep it intact
    if _fits_interval(0.0, total_len, target_h):
        return [spec]

    cut_dists: list[float] = []
    cursor = 0.0
    min_piece = max(80.0, width_mm * 1.5)

    for _ in range(120):
        rem = total_len - cursor
        if rem <= min_piece + 10.0 or _fits_interval(cursor, total_len, target_h):
            break

        # Binary search the longest sub-piece starting at `cursor` that satisfies (safe_long, target_h)
        hi = min(total_len, cursor + safe_long + 50.0)
        lo = min(hi, cursor + min_piece)
        h_lim = target_h
        if not _fits_interval(cursor, lo, h_lim):
            # Very tight curve: relax height limit up to full sheet short side
            h_lim = safe_short
        best_end = lo
        for _ in range(10):
            mid = (lo + hi) / 2.0
            if _fits_interval(cursor, mid, h_lim):
                best_end = mid
                lo = mid
            else:
                hi = mid

        # Snap cut onto a straight segment in the last 40% of this piece if prefer_straight=True
        chosen = best_end
        if prefer_straight:
            snap_min = cursor + (best_end - cursor) * 0.55
            best_straight = None
            for s0, s1, is_line, _idx in intervals:
                if not is_line or (s1 - s0) < 20.0:
                    continue
                cand = min(s1 - 10.0, best_end)
                if cand >= max(s0 + 10.0, snap_min) and _fits_interval(cursor, cand, h_lim):
                    best_straight = cand
            if best_straight is not None:
                chosen = best_straight

        # Avoid leaving a tiny stub at the very end
        if total_len - chosen < min_piece and _fits_interval(cursor, total_len, safe_short):
            break
        if total_len - chosen < min_piece:
            chosen = cursor + (total_len - cursor) / 2.0

        avoid = _collect_avoid_dists(total_len, holes_cfg)
        nudged = _nudge_away_from_features(chosen, avoid, cursor + min_piece * 0.6, total_len - min_piece * 0.6)
        if _fits_interval(cursor, nudged, h_lim):
            chosen = nudged

        cut_dists.append(chosen)
        cursor = chosen

    bounds = [0.0] + cut_dists + [total_len]
    return [
        _slice_chain_interval(
            segs, intervals, bounds[i], bounds[i + 1],
            is_first=(i == 0), is_last=(i == len(bounds) - 2),
            width_mm=width_mm, joint_allowance_mm=joint_allowance_mm, joint_notch_diam_mm=joint_notch_diam_mm,
            orig_total=total_len,
        )
        for i in range(len(bounds) - 1)
    ]


def split_spec_into_parts(
    spec: dict[str, Any],
    width_mm: float,
    num_parts: int,
    prefer_straight: bool = True,
    joint_allowance_mm: float = 0.0,
    joint_notch_diam_mm: float = 0.0,
    holes_cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Split a piece spec into `num_parts` cuttable sub-specs.
    When `prefer_straight=True`, cut points snap onto straight (line) segments if available nearby
    for easier field assembly. Preserves original hole & hanger cutout positions across all parts.
    """
    if num_parts <= 1:
        return [spec]

    segs = _extract_chain_segments(spec)
    if not segs:
        return [spec]

    seg_lens = [_segment_center_length(s, width_mm) for s in segs]
    total_len = sum(seg_lens)
    if total_len <= 10.0:
        return [spec]

    intervals = []
    acc = 0.0
    for i, (s, sl) in enumerate(zip(segs, seg_lens)):
        intervals.append((acc, acc + sl, s.get("type", "line") == "line", i))
        acc += sl

    avoid = _collect_avoid_dists(total_len, holes_cfg)
    target_cuts = [total_len * k / num_parts for k in range(1, num_parts)]
    cut_dists: list[float] = []
    max_snap = (total_len / num_parts) * 0.42
    prev_cut = 15.0

    for tc in target_cuts:
        chosen = tc
        if prefer_straight:
            best_d = max_snap
            for s0, s1, is_line, _idx in intervals:
                if not is_line or (s1 - s0) < 20.0:
                    continue
                cand = max(s0 + 10.0, min(s1 - 10.0, tc))
                if cand <= prev_cut + 15.0 or cand >= total_len - 15.0:
                    continue
                dist_to_target = abs(cand - tc)
                if dist_to_target < best_d:
                    best_d = dist_to_target
                    chosen = cand
        chosen = max(prev_cut + 10.0, min(total_len - 10.0, chosen))
        chosen = _nudge_away_from_features(chosen, avoid, prev_cut + 15.0, total_len - 15.0)
        cut_dists.append(chosen)
        prev_cut = chosen

    bounds = [0.0] + cut_dists + [total_len]
    return [
        _slice_chain_interval(
            segs, intervals, bounds[i], bounds[i + 1],
            is_first=(i == 0), is_last=(i == len(bounds) - 2),
            width_mm=width_mm, joint_allowance_mm=joint_allowance_mm, joint_notch_diam_mm=joint_notch_diam_mm,
            orig_total=total_len,
        )
        for i in range(len(bounds) - 1)
    ]

