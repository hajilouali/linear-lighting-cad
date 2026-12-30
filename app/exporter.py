import io
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import ezdxf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Rectangle

from app.geometry import PieceGeometry, Primitive


def _transform_point(x: float, y: float, angle_deg: float, tx: float, ty: float) -> tuple[float, float]:
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (x * c - y * s + tx, x * s + y * c + ty)


def _add_piece_to_msp(
    msp,
    geom: PieceGeometry,
    tx: float = 0.0,
    ty: float = 0.0,
    angle_deg: float = 0.0,
    label: str = "",
    include_dims: bool = True,
) -> None:
    for p in geom.primitives:
        d = p.data
        if p.kind == "line":
            p1 = _transform_point(d["x1"], d["y1"], angle_deg, tx, ty)
            p2 = _transform_point(d["x2"], d["y2"], angle_deg, tx, ty)
            msp.add_line(p1, p2, dxfattribs={"layer": "CUT_OUTER"})
        elif p.kind == "arc":
            cx, cy = _transform_point(d["cx"], d["cy"], angle_deg, tx, ty)
            msp.add_arc(
                center=(cx, cy),
                radius=d["r"],
                start_angle=(d["start_deg"] + angle_deg) % 360.0,
                end_angle=(d["end_deg"] + angle_deg) % 360.0,
                dxfattribs={"layer": "CUT_OUTER"},
            )
        elif p.kind == "circle":
            cx, cy = _transform_point(d["cx"], d["cy"], angle_deg, tx, ty)
            msp.add_circle(center=(cx, cy), radius=d["r"], dxfattribs={"layer": "CUT_OUTER"})

    for hx, hy, diam in geom.holes:
        cx, cy = _transform_point(hx, hy, angle_deg, tx, ty)
        msp.add_circle(center=(cx, cy), radius=diam / 2.0, dxfattribs={"layer": "CUT_HOLES"})

    for cp in geom.cutouts:
        cd = cp.data
        if cp.kind == "line":
            p1 = _transform_point(cd["x1"], cd["y1"], angle_deg, tx, ty)
            p2 = _transform_point(cd["x2"], cd["y2"], angle_deg, tx, ty)
            msp.add_line(p1, p2, dxfattribs={"layer": "CUT_HOLES"})
        elif cp.kind == "arc":
            cx, cy = _transform_point(cd["cx"], cd["cy"], angle_deg, tx, ty)
            msp.add_arc(
                center=(cx, cy),
                radius=cd["r"],
                start_angle=(cd["start_deg"] + angle_deg) % 360.0,
                end_angle=(cd["end_deg"] + angle_deg) % 360.0,
                dxfattribs={"layer": "CUT_HOLES"},
            )
        elif cp.kind == "circle":
            cx, cy = _transform_point(cd["cx"], cd["cy"], angle_deg, tx, ty)
            msp.add_circle(center=(cx, cy), radius=cd["r"], dxfattribs={"layer": "CUT_HOLES"})

    if label:
        if geom.label_pos:
            lx, ly = _transform_point(geom.label_pos[0], geom.label_pos[1], angle_deg, tx, ty)
            rot = (geom.label_pos[2] + angle_deg) % 360.0
        else:
            poly = geom.to_shapely()
            rep = poly.representative_point()
            lx, ly = _transform_point(rep.x, rep.y, angle_deg, tx, ty)
            rot = angle_deg
        msp.add_text(
            label,
            dxfattribs={"layer": "ENGRAVE_TEXT", "height": 7.0, "rotation": rot},
        ).set_placement((lx, ly))

    if include_dims:
        for dm in geom.dimensions:
            dx, dy = _transform_point(dm.x, dm.y, angle_deg, tx, ty)
            msp.add_text(
                dm.text,
                dxfattribs={"layer": "DIMENSIONS", "height": 18.0},
            ).set_placement((dx, dy))


def _create_dxf_doc():
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 4  # Millimeters
    doc.layers.add("CUT_OUTER", color=7)       # White/Black
    doc.layers.add("CUT_HOLES", color=1)       # Red
    doc.layers.add("ENGRAVE_TEXT", color=5)    # Blue
    doc.layers.add("SHEET_BORDER", color=3)    # Green
    doc.layers.add("DIMENSIONS", color=30)     # Orange (matches user PDFs)
    return doc


def export_drawing_dxf(geom: PieceGeometry, label: str = "") -> bytes:
    doc = _create_dxf_doc()
    msp = doc.modelspace()
    _add_piece_to_msp(msp, geom, label=label, include_dims=True)
    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


def export_nesting_dxf(
    sheets: list[dict[str, Any]],
    pieces_map: dict[int, PieceGeometry],
    sheet_w: float,
    sheet_h: float,
    split_x: float | None = None,
) -> bytes:
    doc = _create_dxf_doc()
    msp = doc.modelspace()
    sheet_spacing = sheet_w + 150.0

    for s_idx, sheet in enumerate(sheets):
        ox = s_idx * sheet_spacing
        oy = 0.0
        msp.add_lwpolyline(
            [(ox, oy), (ox + sheet_w, oy), (ox + sheet_w, oy + sheet_h), (ox, oy + sheet_h), (ox, oy)],
            dxfattribs={"layer": "SHEET_BORDER"},
        )
        if split_x and 0 < split_x < sheet_w:
            msp.add_line((ox + split_x, oy), (ox + split_x, oy + sheet_h), dxfattribs={"layer": "SHEET_BORDER"})
            msp.add_text(f"{int(split_x)}", dxfattribs={"layer": "DIMENSIONS", "height": 40}).set_placement((ox + split_x / 2, oy + sheet_h + 30))
            msp.add_text(f"{int(sheet_w - split_x)}", dxfattribs={"layer": "DIMENSIONS", "height": 40}).set_placement((ox + split_x + (sheet_w - split_x) / 2, oy + sheet_h + 30))

        for item in sheet["placements"]:
            geom = pieces_map[item["drawing_id"]]
            _add_piece_to_msp(
                msp,
                geom,
                tx=ox + item["tx"],
                ty=oy + item["ty"],
                angle_deg=item["angle_deg"],
                label=item.get("code", ""),
                include_dims=False,
            )

    stream = io.StringIO()
    doc.write(stream)
    return stream.getvalue().encode("utf-8")


def _draw_piece_on_ax(
    ax,
    geom: PieceGeometry,
    tx: float = 0.0,
    ty: float = 0.0,
    angle_deg: float = 0.0,
    label: str = "",
    include_dims: bool = True,
) -> None:
    for p in geom.primitives:
        d = p.data
        if p.kind == "line":
            p1 = _transform_point(d["x1"], d["y1"], angle_deg, tx, ty)
            p2 = _transform_point(d["x2"], d["y2"], angle_deg, tx, ty)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#111827", linewidth=1.2)
        elif p.kind == "arc":
            cx, cy = _transform_point(d["cx"], d["cy"], angle_deg, tx, ty)
            s_deg = (d["start_deg"] + angle_deg) % 360.0
            e_deg = (d["end_deg"] + angle_deg) % 360.0
            ax.add_patch(Arc((cx, cy), 2 * d["r"], 2 * d["r"], angle=0, theta1=s_deg, theta2=e_deg, color="#111827", linewidth=1.2))
        elif p.kind == "circle":
            cx, cy = _transform_point(d["cx"], d["cy"], angle_deg, tx, ty)
            ax.add_patch(Circle((cx, cy), d["r"], fill=False, edgecolor="#111827", linewidth=1.2))

    for hx, hy, diam in geom.holes:
        cx, cy = _transform_point(hx, hy, angle_deg, tx, ty)
        ax.add_patch(Circle((cx, cy), max(diam / 2.0, 2.0), fill=False, edgecolor="#dc2626", linewidth=0.9))

    for cp in geom.cutouts:
        cd = cp.data
        if cp.kind == "line":
            p1 = _transform_point(cd["x1"], cd["y1"], angle_deg, tx, ty)
            p2 = _transform_point(cd["x2"], cd["y2"], angle_deg, tx, ty)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#dc2626", linewidth=1.0)
        elif cp.kind == "arc":
            cx, cy = _transform_point(cd["cx"], cd["cy"], angle_deg, tx, ty)
            ax.add_patch(Arc((cx, cy), 2 * cd["r"], 2 * cd["r"], angle=0, theta1=(cd["start_deg"] + angle_deg) % 360.0, theta2=(cd["end_deg"] + angle_deg) % 360.0, color="#dc2626", linewidth=1.0))
        elif cp.kind == "circle":
            cx, cy = _transform_point(cd["cx"], cd["cy"], angle_deg, tx, ty)
            ax.add_patch(Circle((cx, cy), cd["r"], fill=False, edgecolor="#dc2626", linewidth=1.0))

    if label:
        if geom.label_pos:
            lx, ly = _transform_point(geom.label_pos[0], geom.label_pos[1], angle_deg, tx, ty)
        else:
            rep = geom.to_shapely().representative_point()
            lx, ly = _transform_point(rep.x, rep.y, angle_deg, tx, ty)
        ax.text(lx, ly, label, fontsize=7, color="#2563eb", fontweight="bold", ha="center", va="center")

    if include_dims:
        for dm in geom.dimensions:
            dx, dy = _transform_point(dm.x, dm.y, angle_deg, tx, ty)
            ax.text(dx, dy, dm.text, fontsize=9, color="#ea580c", fontweight="bold", ha="center", va="center")


def export_drawing_image(geom: PieceGeometry, fmt: str = "png", title: str = "", subtitle: str = "") -> bytes:
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180 if fmt == "png" else 150)
    _draw_piece_on_ax(ax, geom, include_dims=True)

    poly = geom.to_shapely()
    minx, miny, maxx, maxy = poly.bounds
    pad = max(80.0, max(maxx - minx, maxy - miny) * 0.18)
    ax.set_xlim(minx - pad, maxx + pad)
    ax.set_ylim(miny - pad, maxy + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    header = f"{title}   |   {subtitle}" if subtitle else title
    if header:
        ax.set_title(header, fontsize=10, color="#111827", pad=12)

    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def export_nesting_image(
    sheets: list[dict[str, Any]],
    pieces_map: dict[int, PieceGeometry],
    sheet_w: float,
    sheet_h: float,
    fmt: str = "png",
    title: str = "",
    split_x: float | None = None,
) -> bytes:
    n = max(1, len(sheets))
    fig, axes = plt.subplots(n, 1, figsize=(11, 5.2 * n), dpi=180 if fmt == "png" else 150)
    if n == 1:
        axes = [axes]

    for idx, (ax, sheet) in enumerate(zip(axes, sheets)):
        ax.add_patch(Rectangle((0, 0), sheet_w, sheet_h, fill=False, edgecolor="#0f172a", linewidth=1.6))
        if split_x and 0 < split_x < sheet_w:
            ax.plot([split_x, split_x], [0, sheet_h], color="#0f172a", linewidth=1.2)
            ax.text(split_x / 2, sheet_h + 28, f"{int(split_x)}", color="#ea580c", fontsize=10, ha="center", fontweight="bold")
            ax.text(split_x + (sheet_w - split_x) / 2, sheet_h + 28, f"{int(sheet_w - split_x)}", color="#ea580c", fontsize=10, ha="center", fontweight="bold")

        for item in sheet["placements"]:
            geom = pieces_map[item["drawing_id"]]
            _draw_piece_on_ax(
                ax,
                geom,
                tx=item["tx"],
                ty=item["ty"],
                angle_deg=item["angle_deg"],
                label=item.get("code", ""),
                include_dims=False,
            )

        ax.set_xlim(-60, sheet_w + 60)
        ax.set_ylim(-60, sheet_h + 100)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.set_title(
            f"{title}  -  Sheet #{idx + 1} ({int(sheet_w)}x{int(sheet_h)} mm)  |  Parts: {len(sheet['placements'])}  |  Waste: {sheet['waste_percent']}%",
            fontsize=10,
            color="#111827",
            pad=8,
        )

    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def export_drawing_svg(geom: PieceGeometry) -> str:
    poly = geom.to_shapely()
    minx, miny, maxx, maxy = poly.bounds
    pad = max(70.0, max(maxx - minx, maxy - miny) * 0.16)
    vx, vy = minx - pad, miny - pad
    vw, vh = (maxx - minx) + 2 * pad, (maxy - miny) + 2 * pad

    # Flip Y for SVG so +Y goes up like CAD
    def fy(y: float) -> float:
        return (miny + maxy) - y

    elems = []
    for p in geom.primitives:
        d = p.data
        if p.kind == "line":
            elems.append(
                f'<line x1="{d["x1"]:.2f}" y1="{fy(d["y1"]):.2f}" x2="{d["x2"]:.2f}" y2="{fy(d["y2"]):.2f}" stroke="#0f172a" stroke-width="2.2" />'
            )
        elif p.kind == "circle":
            elems.append(
                f'<circle cx="{d["cx"]:.2f}" cy="{fy(d["cy"]):.2f}" r="{d["r"]:.2f}" fill="none" stroke="#0f172a" stroke-width="2.2" />'
            )
        elif p.kind == "arc":
            a0 = math.radians(d["start_deg"])
            a1 = math.radians(d["end_deg"])
            sweep = (d["end_deg"] - d["start_deg"]) % 360.0
            large_arc = 1 if sweep > 180.0 else 0
            x1 = d["cx"] + d["r"] * math.cos(a0)
            y1 = fy(d["cy"] + d["r"] * math.sin(a0))
            x2 = d["cx"] + d["r"] * math.cos(a1)
            y2 = fy(d["cy"] + d["r"] * math.sin(a1))
            # In flipped Y coordinates, CAD CCW becomes SVG sweep=0
            elems.append(
                f'<path d="M {x1:.2f} {y1:.2f} A {d["r"]:.2f} {d["r"]:.2f} 0 {large_arc} 0 {x2:.2f} {y2:.2f}" fill="none" stroke="#0f172a" stroke-width="2.2" />'
            )

    for hx, hy, diam in geom.holes:
        elems.append(
            f'<circle cx="{hx:.2f}" cy="{fy(hy):.2f}" r="{max(diam / 2.0, 2.5):.2f}" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6" />'
        )

    for cp in geom.cutouts:
        cd = cp.data
        if cp.kind == "line":
            elems.append(f'<line x1="{cd["x1"]:.2f}" y1="{fy(cd["y1"]):.2f}" x2="{cd["x2"]:.2f}" y2="{fy(cd["y2"]):.2f}" stroke="#7c3aed" stroke-width="2.0" />')
        elif cp.kind == "circle":
            elems.append(f'<circle cx="{cd["cx"]:.2f}" cy="{fy(cd["cy"]):.2f}" r="{cd["r"]:.2f}" fill="#ede9fe" stroke="#7c3aed" stroke-width="2.0" />')
        elif cp.kind == "arc":
            a0, a1 = math.radians(cd["start_deg"]), math.radians(cd["end_deg"])
            sweep = (cd["end_deg"] - cd["start_deg"]) % 360.0
            large_arc = 1 if sweep > 180.0 else 0
            x1, y1 = cd["cx"] + cd["r"] * math.cos(a0), fy(cd["cy"] + cd["r"] * math.sin(a0))
            x2, y2 = cd["cx"] + cd["r"] * math.cos(a1), fy(cd["cy"] + cd["r"] * math.sin(a1))
            elems.append(f'<path d="M {x1:.2f} {y1:.2f} A {cd["r"]:.2f} {cd["r"]:.2f} 0 {large_arc} 0 {x2:.2f} {y2:.2f}" fill="none" stroke="#7c3aed" stroke-width="2.0" />')

    font_size = max(14.0, min(32.0, max(vw, vh) * 0.032))
    for dm in geom.dimensions:
        elems.append(
            f'<text class="editable-dim" data-seg="{dm.seg_idx}" data-kind="{dm.kind}" '
            f'x="{dm.x:.2f}" y="{fy(dm.y):.2f}" fill="#ea580c" font-size="{font_size:.1f}" '
            f'font-family="sans-serif" font-weight="700" text-anchor="middle" style="cursor:pointer">'
            f'<title>کلیک برای ویرایش مستقیم</title>{dm.text}</text>'
        )

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vx:.1f} {vy:.1f} {vw:.1f} {vh:.1f}" '
        f'style="width:100%;height:100%;background:#ffffff;border-radius:10px">'
        + "".join(elems)
        + "</svg>"
    )


def export_nesting_svg(
    sheets: list[dict[str, Any]],
    pieces_map: dict[int, PieceGeometry],
    sheet_w: float,
    sheet_h: float,
    split_x: float | None = None,
) -> list[str]:
    svgs = []
    pad = 45.0
    for sheet in sheets:
        elems = [
            f'<rect x="0" y="0" width="{sheet_w:.1f}" height="{sheet_h:.1f}" fill="#f8fafc" stroke="#0f172a" stroke-width="4" />'
        ]
        if split_x and 0 < split_x < sheet_w:
            elems.append(
                f'<line x1="{split_x:.1f}" y1="0" x2="{split_x:.1f}" y2="{sheet_h:.1f}" stroke="#0f172a" stroke-width="3" stroke-dasharray="14,8" />'
            )
            elems.append(f'<text x="{split_x / 2:.1f}" y="-14" fill="#ea580c" font-size="36" font-weight="700" text-anchor="middle">{int(split_x)}</text>')
            elems.append(f'<text x="{split_x + (sheet_w - split_x) / 2:.1f}" y="-14" fill="#ea580c" font-size="36" font-weight="700" text-anchor="middle">{int(sheet_w - split_x)}</text>')

        for item in sheet["placements"]:
            geom = pieces_map[item["drawing_id"]]
            tx, ty, ang = item["tx"], item["ty"], item["angle_deg"]
            pts = [_transform_point(px, py, ang, tx, ty) for px, py in geom.polygon_coords]
            pts_str = " ".join(f"{px:.1f},{sheet_h - py:.1f}" for px, py in pts)
            elems.append(f'<polygon points="{pts_str}" fill="#dbeafe" fill-opacity="0.55" stroke="#1e293b" stroke-width="2.5" />')
            for hx, hy, diam in geom.holes:
                cx, cy = _transform_point(hx, hy, ang, tx, ty)
                elems.append(f'<circle cx="{cx:.1f}" cy="{sheet_h - cy:.1f}" r="{max(diam / 2.0, 2.5):.1f}" fill="#dc2626" />')
            for cp in geom.cutouts:
                cd = cp.data
                if cp.kind == "line":
                    p1 = _transform_point(cd["x1"], cd["y1"], ang, tx, ty)
                    p2 = _transform_point(cd["x2"], cd["y2"], ang, tx, ty)
                    elems.append(f'<line x1="{p1[0]:.1f}" y1="{sheet_h - p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{sheet_h - p2[1]:.1f}" stroke="#7c3aed" stroke-width="2" />')
                elif cp.kind == "circle":
                    cx, cy = _transform_point(cd["cx"], cd["cy"], ang, tx, ty)
                    elems.append(f'<circle cx="{cx:.1f}" cy="{sheet_h - cy:.1f}" r="{cd["r"]:.1f}" fill="none" stroke="#7c3aed" stroke-width="2" />')
            if item.get("code"):
                if geom.label_pos:
                    lx, ly = _transform_point(geom.label_pos[0], geom.label_pos[1], ang, tx, ty)
                else:
                    rep = geom.to_shapely().representative_point()
                    lx, ly = _transform_point(rep.x, rep.y, ang, tx, ty)
                elems.append(f'<text x="{lx:.1f}" y="{sheet_h - ly:.1f}" fill="#1d4ed8" font-size="20" font-weight="700" text-anchor="middle">{item["code"]}</text>')

        svgs.append(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad - 20} {sheet_w + 2 * pad} {sheet_h + 2 * pad + 20}" '
            f'style="width:100%;height:auto;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px">'
            + "".join(elems)
            + "</svg>"
        )
    return svgs


def find_oda_converter() -> str | None:
    candidates = [
        shutil.which("ODAFileConverter"),
        r"C:\Program Files\ODA\ODAFileConverter\ODAFileConverter.exe",
    ]
    oda_root = Path(r"C:\Program Files\ODA")
    if oda_root.exists():
        for exe in oda_root.rglob("ODAFileConverter.exe"):
            candidates.append(str(exe))
    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def convert_dxf_to_dwg(dxf_bytes: bytes) -> bytes | None:
    oda = find_oda_converter()
    if not oda:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        in_dir = Path(tmp) / "in"
        out_dir = Path(tmp) / "out"
        in_dir.mkdir()
        out_dir.mkdir()
        (in_dir / "drawing.dxf").write_bytes(dxf_bytes)
        subprocess.run([oda, str(in_dir), str(out_dir), "ACAD2018", "DWG", "0", "1"], check=True, timeout=30)
        dwg_file = out_dir / "drawing.dwg"
        if dwg_file.exists():
            return dwg_file.read_bytes()
    return None
