import math
from typing import Any

from shapely.affinity import rotate, translate
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from app.geometry import GeometryError, PieceGeometry


def _collides(poly: Polygon, placed_polys: list[Polygon], tree: STRtree | None) -> bool:
    if not placed_polys:
        return False
    if tree is not None:
        return len(tree.query(poly, predicate="intersects")) > 0
    return any(poly.intersects(p) for p in placed_polys)


def _principal_angle_deg(poly: Polygon) -> float:
    """Return the rotation angle (degrees) that aligns the polygon's longest edge horizontally."""
    try:
        mrr = poly.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        if len(coords) >= 4:
            e1 = (coords[1][0] - coords[0][0], coords[1][1] - coords[0][1])
            e2 = (coords[2][0] - coords[1][0], coords[2][1] - coords[1][1])
            l1 = math.hypot(e1[0], e1[1])
            l2 = math.hypot(e2[0], e2[1])
            dx, dy = e1 if l1 >= l2 else e2
            return (-math.degrees(math.atan2(dy, dx))) % 360.0
    except Exception:
        pass
    return 0.0


def _slide_dir(
    cur: Polygon,
    ux: float,
    uy: float,
    max_dist: float,
    placed_polys: list[Polygon],
    tree: STRtree | None,
) -> tuple[float, float, Polygon]:
    if max_dist <= 1.0:
        return 0.0, 0.0, cur
    lo, hi = 0.0, max_dist
    best = 0.0
    for _ in range(8):
        mid = (lo + hi) / 2.0
        cand = translate(cur, xoff=ux * mid, yoff=uy * mid)
        if not _collides(cand, placed_polys, tree):
            best = mid
            lo = mid
        else:
            hi = mid
    if best > 0.4:
        return ux * best, uy * best, translate(cur, xoff=ux * best, yoff=uy * best)
    return 0.0, 0.0, cur


def _compact(
    poly: Polygon,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    zx1: float,
    zy1: float,
    zx2: float,
    zy2: float,
    placed_polys: list[Polygon],
    tree: STRtree | None,
    primary_axis: str = "y",
) -> tuple[float, float, Polygon]:
    """Slide a non-colliding polygon tightly into concave pockets."""
    dx, dy = 0.0, 0.0
    cur = poly
    inv_s2 = 1.0 / math.sqrt(2.0)

    for _ in range(2):
        if primary_axis == "y":
            # Bottom-up horizontal stacking: drop straight down first, then slide left, then diagonal
            sx, sy, cur = _slide_dir(cur, 0.0, -1.0, (y0 + dy) - zy1, placed_polys, tree)
            dx += sx
            dy += sy

            sx, sy, cur = _slide_dir(cur, -1.0, 0.0, (x0 + dx) - zx1, placed_polys, tree)
            dx += sx
            dy += sy

            diag_max = min((x0 + dx) - zx1, (y0 + dy) - zy1) * math.sqrt(2.0)
            sx, sy, cur = _slide_dir(cur, -inv_s2, -inv_s2, diag_max, placed_polys, tree)
            dx += sx
            dy += sy
        else:
            # Left-to-right stacking: slide left first, then down, then diagonal
            sx, sy, cur = _slide_dir(cur, -1.0, 0.0, (x0 + dx) - zx1, placed_polys, tree)
            dx += sx
            dy += sy

            sx, sy, cur = _slide_dir(cur, 0.0, -1.0, (y0 + dy) - zy1, placed_polys, tree)
            dx += sx
            dy += sy

            diag_max = min((x0 + dx) - zx1, (y0 + dy) - zy1) * math.sqrt(2.0)
            sx, sy, cur = _slide_dir(cur, -inv_s2, -inv_s2, diag_max, placed_polys, tree)
            dx += sx
            dy += sy

    return dx, dy, cur


def _build_rot_cache(pieces_map: dict[int, PieceGeometry], gap_mm: float) -> dict[int, list[dict[str, Any]]]:
    half_gap = max(0.5, gap_mm / 2.0)
    rot_cache: dict[int, list[dict[str, Any]]] = {}

    for did, geom in pieces_map.items():
        base_poly = geom.to_shapely()
        p_ang = round(_principal_angle_deg(base_poly), 2)

        # Priority angles: exact flat horizontal (p_ang, p_ang+180), vertical (p_ang+90, p_ang+270),
        # plus cardinal/45°/15° fallbacks deduplicated within 3 degrees.
        raw_angles = [
            p_ang,
            (p_ang + 180.0) % 360.0,
            (p_ang + 90.0) % 360.0,
            (p_ang + 270.0) % 360.0,
            0.0, 90.0, 180.0, 270.0,
            45.0, 135.0, 225.0, 315.0,
        ]
        angles: list[float] = []
        for a in raw_angles:
            a = round(a % 360.0, 2)
            if not any(min(abs(a - b), 360.0 - abs(a - b)) < 3.0 for b in angles):
                angles.append(a)

        variants = []
        for idx, ang in enumerate(angles):
            rpoly = rotate(base_poly, ang, origin=(0, 0))
            minx, miny, maxx, maxy = rpoly.bounds
            norm_poly = translate(rpoly, xoff=-minx, yoff=-miny)
            buf_poly = norm_poly.buffer(half_gap, join_style=2)
            variants.append(
                {
                    "angle_deg": ang,
                    "is_flat": idx < 2,      # aligned horizontally along longest axis
                    "is_vertical": 2 <= idx < 4,
                    "norm_poly": norm_poly,
                    "buf_poly": buf_poly,
                    "w": maxx - minx,
                    "h": maxy - miny,
                    "offset_x": -minx,
                    "offset_y": -miny,
                }
            )
        rot_cache[did] = variants
    return rot_cache


def _run_strategy(
    expanded: list[dict[str, Any]],
    rot_cache: dict[int, list[dict[str, Any]]],
    zones: list[tuple[float, float, float, float]],
    sheet_width_mm: float,
    sheet_height_mm: float,
    margin_mm: float,
    gap_mm: float,
    mode: str,  # "bottom_up" | "left_right"
    allow_oversized_skip: bool = False,
) -> dict[str, Any]:
    sheets: list[dict[str, Any]] = []
    oversized: list[dict[str, Any]] = []
    primary_axis = "y" if mode == "bottom_up" else "x"
    max_hits = 2 if len(expanded) > 35 else 3

    def _new_sheet() -> dict[str, Any]:
        return {
            "placements": [],
            "placed_buf_polys": [],
            "placed_bounds": [],
            "last_by_drawing": {},
            "used_area": 0.0,
            "max_x": margin_mm,
            "max_y": margin_mm,
        }

    def _try_place_on_sheet(sheet: dict[str, Any], item: dict[str, Any]) -> bool:
        did = item["drawing_id"]
        placed_polys = sheet["placed_buf_polys"]
        tree = STRtree(placed_polys) if placed_polys else None
        strip_w = item["width"] + gap_mm

        best_candidate: dict[str, Any] | None = None
        best_score = float("inf")

        last_same = sheet["last_by_drawing"].get(did)
        variants = rot_cache[did]
        if last_same is not None:
            pref_a = last_same[2]
            pref_opp = (pref_a + 180.0) % 360.0
            variants = sorted(
                variants,
                key=lambda v: 0 if abs(v["angle_deg"] - pref_a) < 1.0 else (1 if abs(v["angle_deg"] - pref_opp) < 1.0 else 2),
            )

        for z_idx, (zx1, zy1, zx2, zy2) in enumerate(zones):
            zw = zx2 - zx1
            zh = zy2 - zy1

            for var in variants:
                pw, ph = var["w"], var["h"]
                if pw > zw + 0.1 or ph > zh + 0.1:
                    continue

                max_cx = zx2 - pw
                max_cy = zy2 - ph
                candidates: list[tuple[float, float]] = [(zx1, zy1)]

                # 1. Concentric stacking offsets directly above/below/beside the previous identical piece!
                if last_same is not None and (
                    abs(var["angle_deg"] - last_same[2]) < 1.0
                    or abs(((var["angle_deg"] - last_same[2]) % 360.0) - 180.0) < 1.0
                ):
                    lx, ly, _ = last_same
                    for mult in (1.0, 1.15, 1.35):
                        d = strip_w * mult
                        offsets = (
                            ((0, d), (0, -d), (d, 0), (-d, 0), (d, d), (-d, d), (d, -d))
                            if mode == "bottom_up"
                            else ((d, 0), (-d, 0), (0, d), (0, -d), (d, d), (d, -d), (-d, d))
                        )
                        for ox, oy in offsets:
                            cx, cy = lx + ox, ly + oy
                            if zx1 - 0.1 <= cx <= max_cx + 0.1 and zy1 - 0.1 <= cy <= max_cy + 0.1:
                                candidates.append((max(zx1, min(max_cx, cx)), max(zy1, min(max_cy, cy))))

                # 2. Tight edge & pocket anchors from placed pieces in this zone
                for px1, py1, px2, py2 in sheet["placed_bounds"][-20:]:
                    if px2 < zx1 or px1 > zx2:
                        continue
                    anchors = [
                        (px1, py1 + strip_w),
                        (px1, py2 + 1.0),
                        (px2 + 1.0, py1),
                        (px1 + strip_w, py1),
                        (px1, py1),
                        (px1 + (px2 - px1) * 0.25, py1 + strip_w),
                    ]
                    for cx, cy in anchors:
                        if zx1 - 0.1 <= cx <= max_cx + 0.1 and zy1 - 0.1 <= cy <= max_cy + 0.1:
                            candidates.append((max(zx1, min(max_cx, cx)), max(zy1, min(max_cy, cy))))

                # 3. Scan grid ordered along primary stacking direction
                step_x = max(25.0, min(80.0, pw * 0.30))
                step_y = max(20.0, min(60.0, max(strip_w, ph * 0.30)))
                if mode == "bottom_up":
                    cy = zy1
                    while cy <= max_cy + 0.1:
                        cx = zx1
                        while cx <= max_cx + 0.1:
                            candidates.append((cx, cy))
                            cx += step_x
                        cy += step_y
                else:
                    cx = zx1
                    while cx <= max_cx + 0.1:
                        cy = zy1
                        while cy <= max_cy + 0.1:
                            candidates.append((cx, cy))
                            cy += step_y
                        cx += step_x

                valid_hits = 0
                for cx, cy in candidates:
                    cand_buf = translate(var["buf_poly"], xoff=cx, yoff=cy)
                    if not _collides(cand_buf, placed_polys, tree):
                        cdx, cdy, final_buf = _compact(
                            cand_buf, cx, cy, pw, ph, zx1, zy1, zx2, zy2, placed_polys, tree, primary_axis=primary_axis
                        )
                        fx = cx + cdx
                        fy = cy + cdy
                        if mode == "bottom_up":
                            # Strongly prefer stacking flat pieces horizontally from bottom to top!
                            new_max_y = max(sheet["max_y"], fy + ph)
                            exp_y = max(0.0, (fy + ph) - sheet["max_y"])
                            flat_bonus = 0.0 if var["is_flat"] else (120.0 if var["is_vertical"] else 380.0)
                            score = (
                                z_idx * 10_000_000
                                + new_max_y * 2.4
                                + exp_y * 3.0
                                + (fy + ph * 0.5) * 1.4
                                + (fx + pw * 0.2) * 0.35
                                + flat_bonus
                            )
                        else:
                            new_max_x = max(sheet["max_x"], fx + pw)
                            exp_x = max(0.0, (fx + pw) - sheet["max_x"])
                            vert_bonus = 0.0 if var["is_vertical"] else (120.0 if var["is_flat"] else 380.0)
                            score = (
                                z_idx * 10_000_000
                                + new_max_x * 2.4
                                + exp_x * 3.0
                                + (fx + pw * 0.5) * 1.4
                                + (fy + ph * 0.2) * 0.35
                                + vert_bonus
                            )

                        if score < best_score:
                            best_score = score
                            best_candidate = {
                                "drawing_id": did,
                                "code": item["code"],
                                "fx": fx,
                                "fy": fy,
                                "pw": pw,
                                "ph": ph,
                                "tx": round(fx + var["offset_x"], 2),
                                "ty": round(fy + var["offset_y"], 2),
                                "angle_deg": var["angle_deg"],
                                "buf_poly": final_buf,
                                "area": item["area"],
                            }
                        valid_hits += 1
                        if valid_hits >= max_hits:
                            break

        if best_candidate is None:
            return False

        sheet["placed_buf_polys"].append(best_candidate["buf_poly"])
        sheet["placed_bounds"].append(
            (best_candidate["fx"], best_candidate["fy"], best_candidate["fx"] + best_candidate["pw"], best_candidate["fy"] + best_candidate["ph"])
        )
        sheet["last_by_drawing"][did] = (best_candidate["fx"], best_candidate["fy"], best_candidate["angle_deg"])
        sheet["used_area"] += best_candidate["area"]
        sheet["max_x"] = max(sheet["max_x"], best_candidate["fx"] + best_candidate["pw"])
        sheet["max_y"] = max(sheet["max_y"], best_candidate["fy"] + best_candidate["ph"])
        sheet["placements"].append(
            {
                "drawing_id": best_candidate["drawing_id"],
                "code": best_candidate["code"],
                "tx": best_candidate["tx"],
                "ty": best_candidate["ty"],
                "angle_deg": best_candidate["angle_deg"],
            }
        )
        return True

    for item in expanded:
        placed = False
        for s in sheets:
            if _try_place_on_sheet(s, item):
                placed = True
                break
        if not placed:
            ns = _new_sheet()
            if not _try_place_on_sheet(ns, item):
                if allow_oversized_skip:
                    v0 = rot_cache[item["drawing_id"]][0]
                    oversized.append(
                        {
                            "code": item["code"] or f"P-{item['drawing_id']}",
                            "length_mm": round(max(v0["w"], v0["h"]), 1),
                            "width_mm": round(min(v0["w"], v0["h"]), 1),
                        }
                    )
                    continue
                raise GeometryError(
                    f"قطعه «{item['code']}» از ابعاد ورق ({int(sheet_width_mm)}×{int(sheet_height_mm)} mm) بزرگ‌تر است و جا نمی‌شود."
                )
            sheets.append(ns)

    if not sheets:
        raise GeometryError(
            f"هیچ‌کدام از قطعات در ابعاد ورق ({int(sheet_width_mm)}×{int(sheet_height_mm)} mm) جا نمی‌شوند."
        )

    sheet_area = sheet_width_mm * sheet_height_mm
    total_used = 0.0
    out_sheets = []
    for s in sheets:
        used = s["used_area"]
        total_used += used
        waste = max(0.0, min(100.0, (1.0 - used / sheet_area) * 100.0))
        used_len = min(sheet_width_mm, round(s["max_x"] + margin_mm, 1))
        used_h = min(sheet_height_mm, round(s["max_y"] + margin_mm, 1))
        remnant_len = max(0.0, round(sheet_width_mm - used_len, 1))
        # Effective area is whichever clean rectangular cut (horizontal strip or vertical strip) leaves the largest clean remnant!
        eff_area = min(used_len * sheet_height_mm, sheet_width_mm * used_h)
        eff_waste = max(0.0, min(100.0, (1.0 - used / max(1.0, eff_area)) * 100.0))
        out_sheets.append(
            {
                "placements": s["placements"],
                "used_area_mm2": round(used, 1),
                "waste_percent": round(waste, 1),
                "effective_waste_percent": round(eff_waste, 1),
                "used_length_mm": used_len,
                "used_height_mm": used_h,
                "remnant_length_mm": remnant_len,
            }
        )

    total_area = sheet_area * len(out_sheets)
    overall_waste = max(0.0, min(100.0, (1.0 - total_used / total_area) * 100.0))
    return {
        "sheet_count": len(out_sheets),
        "waste_percent": round(overall_waste, 1),
        "sheets": out_sheets,
        "oversized_pieces": oversized,
    }


def nest_pieces(
    items: list[dict[str, Any]],
    pieces_map: dict[int, PieceGeometry],
    sheet_width_mm: float,
    sheet_height_mm: float,
    margin_mm: float = 10.0,
    gap_mm: float = 4.0,
    split_x_mm: float | None = None,
    allow_oversized_skip: bool = False,
) -> dict[str, Any]:
    """
    True-shape 2D polygon nesting using Principal-Axis flat alignment (horizontal & vertical)
    and dual-strategy (bottom-up horizontal stacking vs left-right vertical stacking), picking the tightest result.
    """
    if sheet_width_mm <= 2 * margin_mm or sheet_height_mm <= 2 * margin_mm:
        raise GeometryError("ابعاد ورق نسبت به حاشیه خیلی کوچک است.")

    zones: list[tuple[float, float, float, float]] = []
    if split_x_mm and margin_mm < split_x_mm < sheet_width_mm - margin_mm:
        zones.append((margin_mm, margin_mm, split_x_mm - gap_mm / 2.0, sheet_height_mm - margin_mm))
        zones.append((split_x_mm + gap_mm / 2.0, margin_mm, sheet_width_mm - margin_mm, sheet_height_mm - margin_mm))
    else:
        zones.append((margin_mm, margin_mm, sheet_width_mm - margin_mm, sheet_height_mm - margin_mm))

    expanded: list[dict[str, Any]] = []
    for it in items:
        did = int(it["drawing_id"])
        qty = max(1, int(it.get("quantity", 1)))
        code = it.get("code", str(did))
        geom = pieces_map[did]
        base_poly = geom.to_shapely()
        bx1, by1, bx2, by2 = base_poly.bounds
        diag = math.hypot(bx2 - bx1, by2 - by1)
        for _ in range(qty):
            expanded.append({"drawing_id": did, "code": code, "area": base_poly.area, "diag": diag, "width": geom.width_mm})

    if not expanded:
        raise GeometryError("هیچ قطعه‌ای برای چیدمان انتخاب نشده است.")

    # Group identical shapes together, largest first, for tight concentric stacking
    expanded.sort(key=lambda x: (x["diag"], x["area"], x["drawing_id"]), reverse=True)
    rot_cache = _build_rot_cache(pieces_map, gap_mm)

    res_bu = _run_strategy(expanded, rot_cache, zones, sheet_width_mm, sheet_height_mm, margin_mm, gap_mm, "bottom_up", allow_oversized_skip=allow_oversized_skip)
    res_lr = _run_strategy(expanded, rot_cache, zones, sheet_width_mm, sheet_height_mm, margin_mm, gap_mm, "left_right", allow_oversized_skip=allow_oversized_skip)

    def _rank(r: dict[str, Any]) -> tuple[int, float, float]:
        last_s = r["sheets"][-1]
        return (r["sheet_count"], r["waste_percent"], last_s["effective_waste_percent"])

    return res_bu if _rank(res_bu) <= _rank(res_lr) else res_lr
