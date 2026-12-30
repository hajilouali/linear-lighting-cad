import io
import os
from pathlib import Path

import ezdxf
import pytest
from fastapi.testclient import TestClient

from app.exporter import export_drawing_dxf, export_drawing_image, export_drawing_svg, export_nesting_dxf
from app.geometry import GeometryError, build_geometry
from app.nesting import nest_pieces


def test_arbitrary_arc_and_smart_hole_suggestion():
    # User's exact example: 35-degree arc, 75cm (750mm) arc length, 5mm inset from BOTH side edges, 5cm end offset, 20cm spacing
    spec = {
        "shape": "chain",
        "segments": [{"type": "arc", "angle_deg": 35, "arc_length_mm": 750, "direction": "left", "arc_ref": "center"}],
    }
    holes_cfg = {
        "enabled": True,
        "hole_layout": "both_edges",
        "side_inset_mm": 5.0,
        "diameter_mm": 4.0,
        "edge_offset_mm": 50.0,
        "spacing_mm": 200.0,
        "spacing_mode": "ask",
    }
    geom = build_geometry(spec, width_mm=54.0, holes_cfg=holes_cfg)

    assert abs(geom.centerline_length_mm - 750.0) < 0.5
    assert geom.hole_report["layout"] == "both_edges"
    assert geom.hole_report["side_inset_mm"] == 5.0
    assert geom.hole_report["needs_confirmation"] is True
    # Both edges get holes (4 on left + 4 on right = 8 total)
    assert geom.hole_report["left_count"] == 4
    assert geom.hole_report["right_count"] == 4
    assert len(geom.holes) == 8

    # Verify every hole is inside the strip polygon and ~5mm from boundary
    poly = geom.to_shapely()
    from shapely.geometry import Point
    for hx, hy, _d in geom.holes:
        pt = Point(hx, hy)
        assert poly.contains(pt)
        assert abs(poly.boundary.distance(pt) - 5.0) < 0.8

    # Exact mode places holes without confirmation prompt
    holes_cfg["spacing_mode"] = "exact"
    geom_exact = build_geometry(spec, width_mm=54.0, holes_cfg=holes_cfg)
    assert geom_exact.hole_report["needs_confirmation"] is False
    assert len(geom_exact.holes) == 8


def test_tight_bend_raises_geometry_error():
    spec = {
        "shape": "chain",
        "segments": [{"type": "arc", "angle_deg": 90, "radius_mm": 20, "direction": "left", "arc_ref": "center"}],
    }
    with pytest.raises(GeometryError):
        build_geometry(spec, width_mm=60.0, holes_cfg={"enabled": False})


def test_dxf_pdf_png_svg_exports():
    spec = {
        "shape": "chain",
        "segments": [
            {"type": "line", "length_mm": 200},
            {"type": "arc", "angle_deg": 90, "arc_length_mm": 393, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": 200},
        ],
    }
    geom = build_geometry(spec, width_mm=60.0, holes_cfg={"enabled": True, "diameter_mm": 5.0, "edge_offset_mm": 50.0, "spacing_mm": 200.0, "spacing_mode": "symmetric"})

    dxf_bytes = export_drawing_dxf(geom, label="L-1001")
    doc = ezdxf.read(io.StringIO(dxf_bytes.decode("utf-8")))
    assert doc.header["$INSUNITS"] == 4
    layers = {e.dxf.layer for e in doc.modelspace()}
    assert "CUT_OUTER" in layers
    assert "CUT_HOLES" in layers

    pdf_bytes = export_drawing_image(geom, fmt="pdf", title="Test")
    assert pdf_bytes.startswith(b"%PDF")

    png_bytes = export_drawing_image(geom, fmt="png", title="Test")
    assert png_bytes.startswith(b"\x89PNG")

    svg = export_drawing_svg(geom)
    assert "<svg" in svg and "<path" in svg


def test_true_shape_nesting_with_split_sheet():
    spec = {
        "shape": "chain",
        "segments": [
            {"type": "line", "length_mm": 200},
            {"type": "arc", "angle_deg": 90, "arc_length_mm": 393, "direction": "left", "arc_ref": "outer"},
            {"type": "line", "length_mm": 200},
        ],
    }
    geom = build_geometry(spec, width_mm=57.0, holes_cfg={"enabled": False})
    res = nest_pieces(
        items=[{"drawing_id": 1, "code": "L-1001", "quantity": 12}],
        pieces_map={1: geom},
        sheet_width_mm=2400,
        sheet_height_mm=1200,
        margin_mm=10,
        gap_mm=4,
        split_x_mm=1800,
    )
    assert res["sheet_count"] == 1
    assert len(res["sheets"][0]["placements"]) == 12
    assert res["sheets"][0]["used_length_mm"] < 1800  # All 12 L-strips fit tightly inside the 1800mm zone!
    assert 0 < res["sheets"][0]["effective_waste_percent"] < 80

    dxf = export_nesting_dxf(res["sheets"], {1: geom}, 2400, 1200, split_x=1800)
    doc = ezdxf.read(io.StringIO(dxf.decode("utf-8")))
    assert len(list(doc.modelspace())) > 10


def test_api_end_to_end_auth_llm_usage_archive_nesting(tmp_path: Path, monkeypatch):
    import app.db as db_mod
    import app.llm as llm_mod

    test_db = tmp_path / "test.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db(test_db)

    from app.main import app

    client = TestClient(app)

    # 1. Auth disabled by default -> works without login
    st = client.get("/api/auth/status").json()
    assert st["auth_enabled"] is False
    assert st["authenticated"] is True

    # 2. Add two LLM providers & log token usage
    r1 = client.post("/api/llms", json={"name": "Gemini", "base_url": "https://example.com/v1", "api_key": "k1", "model": "gemini-flash", "is_default": True})
    assert r1.status_code == 200
    r2 = client.post("/api/llms", json={"name": "Ollama", "base_url": "http://localhost:11434/v1", "api_key": "", "model": "qwen2.5"})
    assert r2.status_code == 200

    llm_mod.log_token_usage(r1.json()["id"], "Gemini", "gemini-flash", {"id": None, "username": "guest"}, 120, 45, 165, "design", db_path=test_db)
    llm_mod.log_token_usage(r2.json()["id"], "Ollama", "qwen2.5", {"id": None, "username": "guest"}, 200, 80, 280, "design", db_path=test_db)

    usage = client.get("/api/llms/usage").json()
    assert usage["totals"]["total_tokens"] == 445
    assert len(usage["by_provider"]) == 2

    # 3. Save drawing & export
    save_res = client.post(
        "/api/drawings",
        json={
            "name": "قوس ۳۵ درجه",
            "customer_name": "شرکت نور",
            "width_mm": 54,
            "quantity": 4,
            "status": "approved",
            "spec": {"shape": "chain", "segments": [{"type": "arc", "angle_deg": 35, "arc_length_mm": 750, "direction": "left", "arc_ref": "center"}]},
            "holes": {"enabled": True, "diameter_mm": 4, "edge_offset_mm": 50, "spacing_mm": 200, "spacing_mode": "symmetric"},
        },
    )
    assert save_res.status_code == 200
    did = save_res.json()["id"]

    assert client.get(f"/api/drawings/{did}/export/dxf").status_code == 200
    assert client.get(f"/api/drawings/{did}/export/pdf").status_code == 200
    assert client.get(f"/api/drawings/{did}/export/png").status_code == 200

    # 4. Run nesting
    nest_res = client.post(
        "/api/nesting/run",
        json={"name": "شیت تست", "sheet_width_mm": 2400, "sheet_height_mm": 1200, "split_x_mm": 1800, "items": [{"drawing_id": did, "quantity": 4}]},
    )
    assert nest_res.status_code == 200
    jid = nest_res.json()["job_id"]
    assert client.get(f"/api/nesting/jobs/{jid}/export/dxf").status_code == 200
    assert client.get(f"/api/nesting/jobs/{jid}/export/pdf").status_code == 200

    # 5. Enable password lock + create operator user + verify login
    assert client.post("/api/auth/toggle", json={"enabled": True}).status_code == 200
    assert client.get("/api/drawings").status_code == 401

    login_res = client.post("/api/auth/login", json={"username": "admin", "password": "admin123"})
    assert login_res.status_code == 200
    assert client.get("/api/drawings").status_code == 200


def test_dxf_axis_import_kink_detection_and_auto_smooth():
    from app.dxf_tools import parse_axis_dxf

    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    # Two lines meeting at a sharp 90-degree corner (kink!)
    msp.add_line((0, 0), (400, 0))
    msp.add_line((400, 0), (400, 400))
    buf = io.StringIO()
    doc.write(buf)
    dxf_bytes = buf.getvalue().encode("utf-8")

    raw = parse_axis_dxf(dxf_bytes, width_mm=54.0, auto_smooth=False)
    assert raw["has_fixable_issues"] is True
    assert any(it["type"] == "kink" for it in raw["issues"])

    smoothed = parse_axis_dxf(dxf_bytes, width_mm=54.0, auto_smooth=True, axis_ref="outer")
    segs = smoothed["spec"]["segments"]
    assert len(segs) == 3  # line -> fillet arc -> line
    assert segs[1]["type"] == "arc"
    assert segs[1]["arc_ref"] == "outer"
    geom = build_geometry(smoothed["spec"], width_mm=54.0, holes_cfg={"enabled": False})
    assert geom.centerline_length_mm > 600

    # Inner edge reference check on an arc DXF
    doc2 = ezdxf.new("R2018")
    doc2.modelspace().add_arc((0, 0), radius=200.0, start_angle=0, end_angle=90)
    b2 = io.StringIO()
    doc2.write(b2)
    res_in = parse_axis_dxf(b2.getvalue().encode("utf-8"), width_mm=60.0, axis_ref="inner")
    res_out = parse_axis_dxf(b2.getvalue().encode("utf-8"), width_mm=60.0, axis_ref="outer")
    g_in = build_geometry(res_in["spec"], width_mm=60.0, holes_cfg={"enabled": False})
    g_out = build_geometry(res_out["spec"], width_mm=60.0, holes_cfg={"enabled": False})
    assert g_in.centerline_length_mm > g_out.centerline_length_mm


def test_custom_cutout_dxf_and_smart_split_with_notch_and_allowance():
    from app.dxf_tools import parse_cutout_dxf
    from app.geometry import split_spec_into_parts

    # Build a synthetic chandelier wire hanger cutout (circle + slot)
    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    msp.add_circle((10, 10), radius=4.0)
    msp.add_line((10, 14), (10, 22))
    buf = io.StringIO()
    doc.write(buf)
    cutout_data = parse_cutout_dxf(buf.getvalue().encode("utf-8"))
    assert len(cutout_data["primitives"]) == 2

    # Long strip with straight segments where cuts should prefer landing
    spec = {
        "shape": "chain",
        "segments": [
            {"type": "line", "length_mm": 600},
            {"type": "arc", "angle_deg": 45, "arc_length_mm": 400, "direction": "left", "arc_ref": "center"},
            {"type": "line", "length_mm": 800},
            {"type": "arc", "angle_deg": 45, "arc_length_mm": 400, "direction": "right", "arc_ref": "center"},
            {"type": "line", "length_mm": 600},
        ],
    }
    holes_cfg = {
        "enabled": False,
        "cutout": {"enabled": True, "primitives": cutout_data["primitives"], "count": 2, "edge_offset_mm": 150},
    }
    full_geom = build_geometry(spec, width_mm=54.0, holes_cfg=holes_cfg)
    assert len(full_geom.cutouts) == 4  # 2 cutouts * 2 primitives each
    svg = export_drawing_svg(full_geom)
    assert 'class="editable-dim"' in svg

    # Split into 2 parts with +5mm allowance and 8mm alignment semicircle notch
    parts = split_spec_into_parts(spec, width_mm=54.0, num_parts=2, prefer_straight=True, joint_allowance_mm=5.0, joint_notch_diam_mm=8.0)
    assert len(parts) == 2
    assert parts[0]["end_notch_diam"] == 8.0
    assert parts[1]["start_notch_diam"] == 8.0
    # Cut landed on the middle straight line (so part 0 ends with a line, part 1 starts with a line)
    assert parts[0]["segments"][-1]["type"] == "line"
    assert parts[1]["segments"][0]["type"] == "line"

    g0 = build_geometry(parts[0], width_mm=54.0, holes_cfg={"enabled": False})
    # End cap notch creates an arc with radius 4.0mm
    assert any(p.kind == "arc" and abs(p.data["r"] - 4.0) < 0.01 for p in g0.primitives)


def test_presplit_dxf_import_and_nesting_api(tmp_path: Path, monkeypatch):
    import app.db as db_mod

    test_db = tmp_path / "test_dxf.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db(test_db)

    from app.main import app

    client = TestClient(app)

    # Create a DXF with 2 separate pre-split closed rectangular strips + 1 hole each
    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (500, 0), (500, 54), (0, 54)], close=True)
    msp.add_circle((50, 27), radius=2.5)
    msp.add_lwpolyline([(0, 200), (450, 200), (450, 254), (0, 254)], close=True)
    msp.add_circle((50, 227), radius=2.5)
    buf = io.StringIO()
    doc.write(buf)

    res = client.post(
        "/api/nesting/run-dxf",
        json={
            "name": "تست DXF خردشده",
            "dxf_text": buf.getvalue(),
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
            "numbering": False,
            "quantity": 2,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["extracted_parts"] == 2
    assert body["sheet_count"] == 1
    assert len(body["sheets"][0]["placements"]) == 4
    # Verify numbering=False produced empty labels
    assert all(p["code"] == "" for p in body["sheets"][0]["placements"])
    # Export DXF & PDF of the pre-split nesting job
    jid = body["job_id"]
    assert client.get(f"/api/nesting/jobs/{jid}/export/dxf").status_code == 200
    assert client.get(f"/api/nesting/jobs/{jid}/export/pdf").status_code == 200


def test_pagination_editing_deletion_and_usage_date_range(tmp_path: Path, monkeypatch):
    import app.db as db_mod
    import app.llm as llm_mod

    test_db = tmp_path / "test_paging.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db(test_db)

    from app.main import app

    client = TestClient(app)

    # 1. Create 3 drawings & verify pagination (latest first) + full edit
    ids = []
    for i in range(3):
        r = client.post(
            "/api/drawings",
            json={
                "name": f"نقشه {i + 1}",
                "customer_name": "مشتری تست",
                "width_mm": 54,
                "quantity": 1,
                "spec": {"shape": "chain", "segments": [{"type": "line", "length_mm": 300 + i * 50}]},
                "holes": {"enabled": False},
            },
        )
        assert r.status_code == 200
        ids.append(r.json()["id"])

    p1 = client.get("/api/drawings?page=1&page_size=2").json()
    assert p1["total"] == 3
    assert p1["total_pages"] == 2
    assert len(p1["items"]) == 2
    assert p1["items"][0]["id"] == ids[2]  # Latest first!

    # Edit drawing #1 geometry & width
    upd = client.patch(
        f"/api/drawings/{ids[0]}",
        json={
            "name": "نقشه ۱ ویرایش‌شده",
            "width_mm": 60,
            "spec": {"shape": "chain", "segments": [{"type": "line", "length_mm": 500}]},
        },
    )
    assert upd.status_code == 200
    p2 = client.get("/api/drawings?page=2&page_size=2").json()
    assert p2["items"][0]["name"] == "نقشه ۱ ویرایش‌شده"
    assert p2["items"][0]["width_mm"] == 60

    # 2. Nesting job create, load, edit in-place, paginate, and delete
    n1 = client.post(
        "/api/nesting/run",
        json={"name": "شیت ۱", "sheet_width_mm": 2400, "sheet_height_mm": 1200, "items": [{"drawing_id": ids[0], "quantity": 2}]},
    )
    assert n1.status_code == 200
    jid = n1.json()["job_id"]

    loaded = client.get(f"/api/nesting/jobs/{jid}").json()
    assert loaded["name"] == "شیت ۱"
    assert len(loaded["svgs"]) == 1

    # Edit nesting job in place
    n1_edit = client.post(
        "/api/nesting/run",
        json={"edit_job_id": jid, "name": "شیت ۱ ویرایش‌شده", "sheet_width_mm": 2400, "sheet_height_mm": 1200, "items": [{"drawing_id": ids[0], "quantity": 3}]},
    )
    assert n1_edit.status_code == 200
    assert n1_edit.json()["job_id"] == jid

    jobs = client.get("/api/nesting/jobs?page=1&page_size=5").json()
    assert jobs["total"] == 1
    assert jobs["items"][0]["name"] == "شیت ۱ ویرایش‌شده"

    assert client.delete(f"/api/nesting/jobs/{jid}").status_code == 200
    assert client.get("/api/nesting/jobs?page=1&page_size=5").json()["total"] == 0

    # 3. Token usage date-range filtering, daily chart data, and pagination
    for _ in range(3):
        llm_mod.log_token_usage(None, "Gemini", "gemini-flash", {"id": None, "username": "guest"}, 100, 50, 150, "design", db_path=test_db)

    u_page = client.get("/api/llms/usage?page=1&page_size=2").json()
    assert u_page["total"] == 3
    assert u_page["total_pages"] == 2
    assert len(u_page["recent"]) == 2
    assert len(u_page["daily"]) == 1
    assert u_page["daily"][0]["total_tokens"] == 450

    # Date filter outside range returns 0
    u_empty = client.get("/api/llms/usage?date_from=2020-01-01&date_to=2020-01-02").json()
    assert u_empty["total"] == 0
    assert u_empty["daily"] == []


def test_per_item_split_preview_and_mixed_nesting(tmp_path: Path, monkeypatch):
    import app.db as db_mod

    test_db = tmp_path / "test_mixed.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db(test_db)

    from app.main import app

    client = TestClient(app)

    # Create 2 drawings
    d1 = client.post(
        "/api/drawings",
        json={
            "name": "قطعه یکپارچه",
            "customer_name": "مشتری الف",
            "width_mm": 54,
            "quantity": 1,
            "spec": {"shape": "chain", "segments": [{"type": "line", "length_mm": 400}]},
            "holes": {"enabled": False},
        },
    ).json()
    d2 = client.post(
        "/api/drawings",
        json={
            "name": "قطعه بزرگ برای تقسیم",
            "customer_name": "مشتری ب",
            "width_mm": 54,
            "quantity": 1,
            "spec": {
                "shape": "chain",
                "segments": [
                    {"type": "line", "length_mm": 400},
                    {"type": "arc", "angle_deg": 45, "arc_length_mm": 300, "direction": "left", "arc_ref": "center"},
                    {"type": "line", "length_mm": 400},
                ],
            },
            "holes": {"enabled": False},
        },
    ).json()

    # 1. Preview system split for d2
    prev_sys = client.post(
        "/api/nesting/preview-item",
        json={
            "item": {
                "drawing_id": d2["id"],
                "quantity": 1,
                "split_mode": "system",
                "split_parts": 2,
                "prefer_straight_cuts": True,
                "joint_notch_diam_mm": 6.0,
                "numbering": True,
            },
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
        },
    )
    assert prev_sys.status_code == 200
    assert prev_sys.json()["part_count"] == 2
    assert all("<svg" in p["svg"] for p in prev_sys.json()["parts"])

    # 2. Build a user pre-split DXF with 2 pieces and preview it
    doc = ezdxf.new("R2018")
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (300, 0), (300, 54), (0, 54)], close=True)
    msp.add_lwpolyline([(0, 150), (320, 150), (320, 204), (0, 204)], close=True)
    buf = io.StringIO()
    doc.write(buf)
    user_dxf = buf.getvalue()

    prev_dxf = client.post(
        "/api/nesting/preview-item",
        json={
            "item": {"drawing_id": d1["id"], "quantity": 1, "split_mode": "user_dxf", "numbering": True, "dxf_text": user_dxf},
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
        },
    )
    assert prev_dxf.status_code == 200
    assert prev_dxf.json()["part_count"] == 2

    # 3. First test /api/nesting/optimize (preview WITHOUT saving to DB)
    opt = client.post(
        "/api/nesting/optimize",
        json={
            "name": "شیت ترکیبی",
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
            "items": [
                {"drawing_id": d1["id"], "quantity": 1, "split_mode": "none", "numbering": False},
                {"drawing_id": d2["id"], "quantity": 1, "split_mode": "system", "split_parts": 2, "prefer_straight_cuts": True, "numbering": True},
                {"drawing_id": d1["id"], "quantity": 1, "split_mode": "user_dxf", "numbering": True, "dxf_text": user_dxf},
            ],
        },
    )
    assert opt.status_code == 200
    assert len(opt.json()["plan"]) == 3
    assert client.get("/api/nesting/jobs").json()["total"] == 0  # NOT saved yet!

    # 4. Now save via /api/nesting/run and verify L1-1/L1-2 and L2-1/L2-2 multi-drawing numbering
    run = client.post(
        "/api/nesting/run",
        json={
            "name": "شیت ترکیبی",
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
            "items": [
                {"drawing_id": d1["id"], "quantity": 1, "split_mode": "none", "numbering": False},
                {"drawing_id": d2["id"], "quantity": 1, "split_mode": "system", "split_parts": 2, "prefer_straight_cuts": True, "numbering": True},
                {"drawing_id": d1["id"], "quantity": 1, "split_mode": "user_dxf", "numbering": True, "dxf_text": user_dxf},
            ],
        },
    )
    assert run.status_code == 200
    placements = run.json()["sheets"][0]["placements"]
    assert len(placements) == 5  # 1 intact + 2 system split + 2 user DXF
    codes = [p["code"] for p in placements]
    assert "" in codes  # d1 intact never gets numbered
    assert "L1-1" in codes and "L1-2" in codes  # 1st split drawing
    assert "L2-1" in codes and "L2-2" in codes  # 2nd split drawing

    # Round-trip test: export DXF of a curved strip and re-import via parse_presplit_dxf
    from app.dxf_tools import parse_presplit_dxf
    dxf_out = client.get(f"/api/drawings/{d2['id']}/export/dxf").content
    reimported = parse_presplit_dxf(dxf_out)
    assert len(reimported) == 1


def test_adaptive_variable_length_split_fits_huge_wavy_strip():
    from app.geometry import split_spec_adaptive

    # Huge ~8.5-meter wavy strip with alternating long straight/gentle arcs and tight bends
    spec = {
        "shape": "chain",
        "segments": [
            {"type": "line", "length_mm": 1200},
            {"type": "arc", "angle_deg": 110, "radius_mm": 220, "direction": "left", "arc_ref": "center"},
            {"type": "line", "length_mm": 1500},
            {"type": "arc", "angle_deg": 25, "arc_length_mm": 1400, "direction": "right", "arc_ref": "center"},
            {"type": "line", "length_mm": 1100},
            {"type": "arc", "angle_deg": 120, "radius_mm": 200, "direction": "left", "arc_ref": "center"},
            {"type": "line", "length_mm": 1400},
        ],
    }
    sub_specs = split_spec_adaptive(
        spec,
        width_mm=57.0,
        zone_w=1788.0,
        zone_h=1180.0,
        gap_mm=4.0,
        prefer_straight=True,
        joint_allowance_mm=2.0,
        joint_notch_diam_mm=6.0,
    )
    assert len(sub_specs) >= 4
    geoms = [build_geometry(s, 57.0, {"enabled": False}) for s in sub_specs]
    lengths = [g.centerline_length_mm for g in geoms]
    # Pieces have adaptive variable lengths (not all identical!)
    assert max(lengths) - min(lengths) > 50.0

    # Every single adaptive piece MUST fit cleanly inside the 2400x1200 (1800+600) sheet!
    pmap = {i + 1: g for i, g in enumerate(geoms)}
    items = [{"drawing_id": i + 1, "code": str(i + 1), "quantity": 1} for i in range(len(geoms))]
    res = nest_pieces(items, pmap, 2400, 1200, margin_mm=10, gap_mm=4, split_x_mm=1800)
    assert res["sheet_count"] == 1
    assert len(res["sheets"][0]["placements"]) == len(geoms)


def test_split_preserves_exact_cutout_and_screw_hole_counts():
    from app.geometry import split_spec_adaptive, split_spec_into_parts

    # 4-meter strip with 10 chandelier hanger cutouts and dual-edge screw holes
    spec = {
        "shape": "chain",
        "segments": [
            {"type": "line", "length_mm": 1500},
            {"type": "arc", "angle_deg": 40, "arc_length_mm": 1000, "direction": "left", "arc_ref": "center"},
            {"type": "line", "length_mm": 1500},
        ],
    }
    holes_cfg = {
        "enabled": True,
        "hole_layout": "both_edges",
        "side_inset_mm": 5.0,
        "diameter_mm": 4.0,
        "edge_offset_mm": 50.0,
        "spacing_mm": 200.0,
        "spacing_mode": "symmetric",
        "cutout": {
            "enabled": True,
            "primitives": [{"kind": "circle", "data": {"cx": 0.0, "cy": 0.0, "r": 5.0}}],
            "count": 10,
            "edge_offset_mm": 150.0,
        },
    }

    full_geom = build_geometry(spec, 57.0, holes_cfg)
    assert full_geom.hole_report["cutout_count"] == 10

    # Manual 4-part split: total cutouts across all 4 parts MUST still be 10 (not 40!)
    parts = split_spec_into_parts(spec, 57.0, 4, prefer_straight=True, holes_cfg=holes_cfg)
    geoms = [build_geometry(p, 57.0, holes_cfg) for p in parts]
    total_cutouts = sum(g.hole_report.get("cutout_count", 0) for g in geoms)
    assert total_cutouts == 10
    assert all(g.hole_report.get("cutout_count", 0) < 10 for g in geoms)

    # Adaptive split: total cutouts across all adaptive parts MUST also be 10!
    ad_parts = split_spec_adaptive(spec, 57.0, zone_w=1780, zone_h=1180, gap_mm=4.0, prefer_straight=True, holes_cfg=holes_cfg)
    ad_geoms = [build_geometry(p, 57.0, holes_cfg) for p in ad_parts]
    assert sum(g.hole_report.get("cutout_count", 0) for g in ad_geoms) == 10


def test_combined_archive_and_multiple_multi_piece_dxf_files(tmp_path: Path, monkeypatch):
    import app.db as db_mod

    test_db = tmp_path / "test_multi_dxf.db"
    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    db_mod.init_db(test_db)

    from app.main import app

    client = TestClient(app)

    # 1. Save 1 archived drawing
    d1 = client.post(
        "/api/drawings",
        json={
            "name": "نور خطی آرشیوی",
            "customer_name": "مشتری تست",
            "width_mm": 54,
            "quantity": 1,
            "spec": {"shape": "chain", "segments": [{"type": "line", "length_mm": 400}]},
            "holes": {"enabled": False},
        },
    ).json()

    # 2. Build DXF #1 with 2 separate pieces (1 closed polyline + 1 standalone outer circle diffuser!)
    doc1 = ezdxf.new("R2018")
    m1 = doc1.modelspace()
    m1.add_lwpolyline([(0, 0), (300, 0), (300, 60), (0, 60)], close=True)
    m1.add_circle((500, 100), radius=80.0)
    b1 = io.StringIO()
    doc1.write(b1)
    dxf1 = b1.getvalue()

    # 3. Build DXF #2 with 2 separate polylines
    doc2 = ezdxf.new("R2018")
    m2 = doc2.modelspace()
    m2.add_lwpolyline([(0, 0), (250, 0), (250, 50), (0, 50)], close=True)
    m2.add_lwpolyline([(0, 120), (280, 120), (280, 170), (0, 170)], close=True)
    b2 = io.StringIO()
    doc2.write(b2)
    dxf2 = b2.getvalue()

    # Inspect endpoint detects exact piece counts
    ins1 = client.post("/api/nesting/inspect-dxf", json={"filename": "dif1.dxf", "dxf_text": dxf1})
    assert ins1.status_code == 200
    assert ins1.json()["part_count"] == 2

    # Combined nesting: 1 archived drawing (x2) + dif1.dxf (2 parts x2 = 4) + dif2.dxf (2 parts x3 = 6) => 12 total parts!
    run = client.post(
        "/api/nesting/run",
        json={
            "name": "شیت ترکیبی آرشیو + چند DXF",
            "sheet_width_mm": 2400,
            "sheet_height_mm": 1200,
            "items": [{"drawing_id": d1["id"], "quantity": 2, "split_mode": "none"}],
            "dxf_files": [
                {"filename": "dif1.dxf", "dxf_text": dxf1, "quantity": 2, "numbering": False},
                {"filename": "dif2.dxf", "dxf_text": dxf2, "quantity": 3, "numbering": True},
            ],
        },
    )
    assert run.status_code == 200
    body = run.json()
    assert body["sheet_count"] == 1
    assert len(body["sheets"][0]["placements"]) == 12
    assert len(body["plan"]) == 3
    # Export DXF works cleanly for the combined job
    assert client.get(f"/api/nesting/jobs/{body['job_id']}/export/dxf").status_code == 200
