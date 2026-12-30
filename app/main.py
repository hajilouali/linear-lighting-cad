import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.auth import (
    GUEST_USER,
    authenticate_user,
    get_current_user,
    get_user_by_token,
    is_auth_enabled,
    require_admin,
    revoke_session,
)
from app.db import get_conn, hash_password, init_db, set_setting, utc_now
from app.exporter import (
    convert_dxf_to_dwg,
    export_drawing_dxf,
    export_drawing_image,
    export_drawing_svg,
    export_nesting_dxf,
    export_nesting_image,
    export_nesting_svg,
    find_oda_converter,
)
from app.dxf_tools import parse_axis_dxf, parse_cutout_dxf, parse_presplit_dxf
from app.geometry import GeometryError, PieceGeometry, Primitive, build_geometry, get_spec_splits, piece_mrr_dims, split_spec_adaptive, split_spec_into_parts
from app.llm import call_llm_json, get_provider, test_llm_provider
from app.nesting import nest_pieces

BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(title="نور خطی CAD — سیستم طراحی و چیدمان لیزر", lifespan=lifespan)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------- Schemas ----------------

class LoginReq(BaseModel):
    username: str
    password: str


class ToggleAuthReq(BaseModel):
    enabled: bool


class UserCreateReq(BaseModel):
    username: str
    display_name: str
    password: str
    role: str = "operator"


class UserUpdateReq(BaseModel):
    display_name: str | None = None
    password: str | None = None
    role: str | None = None
    active: bool | None = None


class PresetCreateReq(BaseModel):
    category: str  # width | sheet | hole
    name: str
    value: dict[str, Any]


class LLMCreateReq(BaseModel):
    name: str
    base_url: str
    api_key: str = ""
    model: str
    is_default: bool = False


class LLMUpdateReq(BaseModel):
    name: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    model: str | None = None
    is_default: bool | None = None


class ParsePromptReq(BaseModel):
    prompt: str
    provider_id: int | None = None


class PreviewReq(BaseModel):
    spec: dict[str, Any]
    width_mm: float
    holes: dict[str, Any] = Field(default_factory=dict)


class DrawingSaveReq(BaseModel):
    code: str = ""
    name: str
    customer_name: str
    width_mm: float
    quantity: int = 1
    status: str = "draft"
    spec: dict[str, Any]
    holes: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""


class DrawingUpdateReq(BaseModel):
    name: str | None = None
    customer_name: str | None = None
    width_mm: float | None = None
    quantity: int | None = None
    status: str | None = None
    spec: dict[str, Any] | None = None
    holes: dict[str, Any] | None = None
    notes: str | None = None


class NestItemReq(BaseModel):
    drawing_id: int
    quantity: int = 1
    split_mode: str = "none"  # "none" | "system" | "user_dxf"
    split_parts: int = 1
    auto_split_oversized: bool | None = None
    prefer_straight_cuts: bool | None = None
    joint_allowance_mm: float | None = None
    joint_notch_diam_mm: float | None = None
    numbering: bool | None = None
    dxf_text: str | None = None


class NestPreviewItemReq(BaseModel):
    item: NestItemReq
    sheet_width_mm: float = 2400.0
    sheet_height_mm: float = 1200.0
    margin_mm: float = 10.0
    split_x_mm: float | None = None


class NestDxfFileReq(BaseModel):
    filename: str
    dxf_text: str
    quantity: int = 1
    numbering: bool = False


class InspectDxfReq(BaseModel):
    filename: str = "file.dxf"
    dxf_text: str


class NestRunReq(BaseModel):
    edit_job_id: int | None = None
    name: str = "شیت برش لیزر"
    sheet_width_mm: float
    sheet_height_mm: float
    margin_mm: float = 10.0
    gap_mm: float = 4.0
    split_x_mm: float | None = None
    auto_split_oversized: bool = False
    prefer_straight_cuts: bool = True
    joint_allowance_mm: float = 0.0
    joint_notch_diam_mm: float = 0.0
    numbering: bool = True
    items: list[NestItemReq] = Field(default_factory=list)
    dxf_files: list[NestDxfFileReq] = Field(default_factory=list)


class ImportAxisReq(BaseModel):
    dxf_text: str
    width_mm: float = 54.0
    auto_smooth: bool = False
    axis_ref: str = "center"  # "center" | "outer" | "inner"


class CutoutUploadReq(BaseModel):
    name: str
    dxf_text: str


class NestDxfReq(BaseModel):
    name: str = "شیت از DXF خردشده"
    dxf_text: str
    sheet_width_mm: float
    sheet_height_mm: float
    margin_mm: float = 10.0
    gap_mm: float = 4.0
    split_x_mm: float | None = None
    numbering: bool = True
    quantity: int = 1


# ---------------- Root ----------------

@app.get("/", response_class=HTMLResponse)
def index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>UI not found</h1>", status_code=404)
    return FileResponse(str(index_file))


# ---------------- Auth & Users ----------------

@app.get("/api/auth/status")
def auth_status(session_token: str | None = Cookie(default=None)):
    enabled = is_auth_enabled()
    user = get_user_by_token(session_token)
    if not enabled and not user:
        user = GUEST_USER
    return {
        "auth_enabled": enabled,
        "authenticated": (not enabled) or (user is not None),
        "user": user,
        "oda_available": find_oda_converter() is not None,
    }


@app.post("/api/auth/login")
def login(req: LoginReq, response: Response):
    res = authenticate_user(req.username, req.password)
    if not res:
        raise HTTPException(status_code=401, detail="نام کاربری یا رمز عبور اشتباه است")
    response.set_cookie(
        key="session_token",
        value=res["token"],
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
    )
    return res


@app.post("/api/auth/logout")
def logout(response: Response, session_token: str | None = Cookie(default=None)):
    revoke_session(session_token)
    response.delete_cookie("session_token")
    return {"ok": True}


@app.post("/api/auth/toggle")
def toggle_auth(req: ToggleAuthReq, user: dict[str, Any] = Depends(get_current_user)):
    require_admin(user)
    set_setting("auth_enabled", "1" if req.enabled else "0")
    return {"auth_enabled": req.enabled}


@app.get("/api/users")
def list_users(user: dict[str, Any] = Depends(get_current_user)):
    require_admin(user)
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, display_name, role, active, created_at FROM users ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


@app.post("/api/users")
def create_user(req: UserCreateReq, user: dict[str, Any] = Depends(get_current_user)):
    require_admin(user)
    if not req.username.strip() or len(req.password) < 4:
        raise HTTPException(status_code=400, detail="نام کاربری الزامی و رمز عبور حداقل ۴ کاراکتر است")
    pw_hash, salt = hash_password(req.password)
    try:
        with get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, display_name, role, password_hash, salt, active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                (req.username.strip(), req.display_name.strip() or req.username.strip(), req.role, pw_hash, salt, utc_now()),
            )
            uid = cur.lastrowid
    except Exception:
        raise HTTPException(status_code=400, detail="این نام کاربری قبلاً ثبت شده است")
    return {"id": uid, "username": req.username.strip()}


@app.patch("/api/users/{user_id}")
def update_user(user_id: int, req: UserUpdateReq, user: dict[str, Any] = Depends(get_current_user)):
    require_admin(user)
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="کاربر یافت نشد")
        display_name = req.display_name if req.display_name is not None else row["display_name"]
        role = req.role if req.role is not None else row["role"]
        active = (1 if req.active else 0) if req.active is not None else row["active"]
        if req.password:
            pw_hash, salt = hash_password(req.password)
            conn.execute(
                "UPDATE users SET display_name=?, role=?, active=?, password_hash=?, salt=? WHERE id=?",
                (display_name, role, active, pw_hash, salt, user_id),
            )
        else:
            conn.execute(
                "UPDATE users SET display_name=?, role=?, active=? WHERE id=?",
                (display_name, role, active, user_id),
            )
    return {"ok": True}


@app.delete("/api/users/{user_id}")
def delete_user(user_id: int, user: dict[str, Any] = Depends(get_current_user)):
    require_admin(user)
    with get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) FROM users WHERE active = 1").fetchone()[0]
        if count <= 1:
            raise HTTPException(status_code=400, detail="حداقل یک کاربر فعال باید باقی بماند")
        conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return {"ok": True}


# ---------------- Presets ----------------

@app.get("/api/presets")
def list_presets(_user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM presets ORDER BY category, id").fetchall()
    return [
        {"id": r["id"], "category": r["category"], "name": r["name"], "value": json.loads(r["value_json"])}
        for r in rows
    ]


@app.post("/api/presets")
def create_preset(req: PresetCreateReq, _user: dict[str, Any] = Depends(get_current_user)):
    if req.category not in ("width", "sheet", "hole", "cutout"):
        raise HTTPException(status_code=400, detail="دسته‌بندی نامعتبر است")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO presets (category, name, value_json, created_at) VALUES (?, ?, ?, ?)",
            (req.category, req.name.strip(), json.dumps(req.value, ensure_ascii=False), utc_now()),
        )
    return {"id": cur.lastrowid, "category": req.category, "name": req.name.strip(), "value": req.value}


@app.post("/api/presets/cutout")
def upload_cutout_preset(req: CutoutUploadReq, _user: dict[str, Any] = Depends(get_current_user)):
    if not req.name.strip():
        raise HTTPException(status_code=400, detail="نام طرح سوراخ آویز الزامی است")
    try:
        parsed = parse_cutout_dxf(req.dxf_text.encode("utf-8"))
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO presets (category, name, value_json, created_at) VALUES (?, ?, ?, ?)",
            ("cutout", req.name.strip(), json.dumps(parsed, ensure_ascii=False), utc_now()),
        )
    return {"id": cur.lastrowid, "category": "cutout", "name": req.name.strip(), "value": parsed}


@app.delete("/api/presets/{preset_id}")
def delete_preset(preset_id: int, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM presets WHERE id = ?", (preset_id,))
    return {"ok": True}


# ---------------- Multi-LLM & Usage ----------------

@app.get("/api/llms")
def list_llms(_user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM llm_providers ORDER BY is_default DESC, id ASC").fetchall()
    out = []
    for r in rows:
        out.append(
            {
                "id": r["id"],
                "name": r["name"],
                "base_url": r["base_url"],
                "model": r["model"],
                "is_default": bool(r["is_default"]),
                "has_api_key": bool(r["api_key"]),
                "created_at": r["created_at"],
            }
        )
    return out


@app.post("/api/llms")
def create_llm(req: LLMCreateReq, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        if req.is_default:
            conn.execute("UPDATE llm_providers SET is_default = 0")
        count = conn.execute("SELECT COUNT(*) FROM llm_providers").fetchone()[0]
        is_def = 1 if (req.is_default or count == 0) else 0
        cur = conn.execute(
            "INSERT INTO llm_providers (name, base_url, api_key, model, is_default, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (req.name.strip(), req.base_url.strip(), req.api_key.strip(), req.model.strip(), is_def, utc_now()),
        )
    return {"id": cur.lastrowid}


@app.patch("/api/llms/{llm_id}")
def update_llm(llm_id: int, req: LLMUpdateReq, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM llm_providers WHERE id = ?", (llm_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="پروفایل LLM یافت نشد")
        if req.is_default:
            conn.execute("UPDATE llm_providers SET is_default = 0")
        name = req.name.strip() if req.name is not None else row["name"]
        base_url = req.base_url.strip() if req.base_url is not None else row["base_url"]
        api_key = req.api_key.strip() if req.api_key is not None else row["api_key"]
        model = req.model.strip() if req.model is not None else row["model"]
        is_default = (1 if req.is_default else 0) if req.is_default is not None else row["is_default"]
        conn.execute(
            "UPDATE llm_providers SET name=?, base_url=?, api_key=?, model=?, is_default=? WHERE id=?",
            (name, base_url, api_key, model, is_default, llm_id),
        )
    return {"ok": True}


@app.delete("/api/llms/{llm_id}")
def delete_llm(llm_id: int, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM llm_providers WHERE id = ?", (llm_id,))
    return {"ok": True}


@app.post("/api/llms/{llm_id}/test")
async def test_llm(llm_id: int, user: dict[str, Any] = Depends(get_current_user)):
    provider = get_provider(llm_id)
    if not provider:
        raise HTTPException(status_code=404, detail="پروفایل LLM یافت نشد")
    try:
        return await test_llm_provider(provider, user)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"خطا در اتصال به LLM: {exc}")


@app.get("/api/llms/usage")
def llm_usage_report(
    date_from: str = "",
    date_to: str = "",
    page: int = 1,
    page_size: int = 15,
    _user: dict[str, Any] = Depends(get_current_user),
):
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    where = "WHERE 1=1"
    params: list[Any] = []
    if date_from.strip():
        where += " AND substr(created_at, 1, 10) >= ?"
        params.append(date_from.strip()[:10])
    if date_to.strip():
        where += " AND substr(created_at, 1, 10) <= ?"
        params.append(date_to.strip()[:10])

    with get_conn() as conn:
        by_provider = conn.execute(
            f"""
            SELECT provider_name, model,
                   COUNT(*) AS calls,
                   SUM(prompt_tokens) AS prompt_tokens,
                   SUM(completion_tokens) AS completion_tokens,
                   SUM(total_tokens) AS total_tokens
            FROM llm_usage
            {where}
            GROUP BY provider_name, model
            ORDER BY total_tokens DESC
            """,
            params,
        ).fetchall()
        daily = conn.execute(
            f"""
            SELECT substr(created_at, 1, 10) AS day,
                   COUNT(*) AS calls,
                   SUM(prompt_tokens) AS prompt_tokens,
                   SUM(completion_tokens) AS completion_tokens,
                   SUM(total_tokens) AS total_tokens
            FROM llm_usage
            {where}
            GROUP BY day
            ORDER BY day ASC
            """,
            params,
        ).fetchall()
        totals = conn.execute(
            f"""
            SELECT COUNT(*) AS calls,
                   COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                   COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                   COALESCE(SUM(total_tokens), 0) AS total_tokens
            FROM llm_usage
            {where}
            """,
            params,
        ).fetchone()
        total_rows = int(totals["calls"])
        total_pages = max(1, (total_rows + page_size - 1) // page_size)
        offset = (page - 1) * page_size
        recent = conn.execute(
            f"""
            SELECT id, provider_name, model, username, prompt_tokens, completion_tokens, total_tokens, action, created_at
            FROM llm_usage
            {where}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            [*params, page_size, offset],
        ).fetchall()
    return {
        "totals": dict(totals),
        "by_provider": [dict(r) for r in by_provider],
        "daily": [dict(r) for r in daily],
        "recent": [dict(r) for r in recent],
        "page": page,
        "page_size": page_size,
        "total": total_rows,
        "total_pages": total_pages,
    }


# ---------------- Design & Preview ----------------

@app.post("/api/design/parse")
async def parse_design_prompt(req: ParsePromptReq, user: dict[str, Any] = Depends(get_current_user)):
    provider = get_provider(req.provider_id)
    if not provider:
        raise HTTPException(status_code=400, detail="ابتدا در بخش تنظیمات حداقل یک LLM تعریف کنید.")
    try:
        spec, usage = await call_llm_json(req.prompt, provider, user, action="design")
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"خطا در ارتباط با هوش مصنوعی: {exc}")
    if "error" in spec:
        raise HTTPException(status_code=400, detail=spec["error"])
    return {"spec": spec, "usage": usage, "provider_name": provider["name"]}


@app.post("/api/design/import-axis")
def import_axis(req: ImportAxisReq, _user: dict[str, Any] = Depends(get_current_user)):
    try:
        return parse_axis_dxf(req.dxf_text.encode("utf-8"), width_mm=req.width_mm, auto_smooth=req.auto_smooth, axis_ref=req.axis_ref)
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/design/preview")
def preview_design(req: PreviewReq, _user: dict[str, Any] = Depends(get_current_user)):
    try:
        geom = build_geometry(req.spec, req.width_mm, req.holes)
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {
        "svg": export_drawing_svg(geom),
        "centerline_length_mm": geom.centerline_length_mm,
        "outer_length_mm": geom.outer_length_mm,
        "width_mm": geom.width_mm,
        "splits": get_spec_splits(req.spec),
        "hole_report": geom.hole_report,
    }


# ---------------- Drawings Archive ----------------

@app.get("/api/drawings")
def list_drawings(
    q: str = "",
    status: str = "",
    page: int = 1,
    page_size: int = 10,
    _user: dict[str, Any] = Depends(get_current_user),
):
    page = max(1, page)
    page_size = max(1, min(200, page_size))
    where = "WHERE 1=1"
    params: list[Any] = []
    if q.strip():
        like = f"%{q.strip()}%"
        where += " AND (name LIKE ? OR customer_name LIKE ? OR code LIKE ?)"
        params.extend([like, like, like])
    if status.strip():
        where += " AND status = ?"
        params.append(status.strip())

    with get_conn() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM drawings {where}", params).fetchone()[0]
        total_pages = max(1, (total + page_size - 1) // page_size)
        offset = (page - 1) * page_size
        rows = conn.execute(
            f"SELECT * FROM drawings {where} ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["spec"] = json.loads(d.pop("spec_json"))
        d["holes"] = json.loads(d.pop("holes_json"))
        items.append(d)
    return {"items": items, "total": total, "page": page, "page_size": page_size, "total_pages": total_pages}


@app.post("/api/drawings")
def save_drawing(req: DrawingSaveReq, user: dict[str, Any] = Depends(get_current_user)):
    # Validate geometry before saving
    try:
        build_geometry(req.spec, req.width_mm, req.holes)
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    now = utc_now()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO drawings
            (code, name, customer_name, width_mm, quantity, status, spec_json, holes_json, notes, created_by, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.code.strip() or "TEMP",
                req.name.strip(),
                req.customer_name.strip(),
                req.width_mm,
                max(1, req.quantity),
                req.status,
                json.dumps(req.spec, ensure_ascii=False),
                json.dumps(req.holes, ensure_ascii=False),
                req.notes.strip(),
                user.get("username", "guest"),
                now,
                now,
            ),
        )
        did = cur.lastrowid
        code = req.code.strip() or f"L-{1000 + did}"
        conn.execute("UPDATE drawings SET code = ? WHERE id = ?", (code, did))
    return {"id": did, "code": code}


@app.patch("/api/drawings/{drawing_id}")
def update_drawing(drawing_id: int, req: DrawingUpdateReq, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM drawings WHERE id = ?", (drawing_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="نقشه یافت نشد")
        new_width = req.width_mm if req.width_mm is not None else row["width_mm"]
        new_spec = req.spec if req.spec is not None else json.loads(row["spec_json"])
        new_holes = req.holes if req.holes is not None else json.loads(row["holes_json"])
        if req.spec is not None or req.width_mm is not None or req.holes is not None:
            try:
                build_geometry(new_spec, new_width, new_holes)
            except GeometryError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
        conn.execute(
            "UPDATE drawings SET name=?, customer_name=?, width_mm=?, quantity=?, status=?, spec_json=?, holes_json=?, notes=?, updated_at=? WHERE id=?",
            (
                req.name.strip() if req.name is not None else row["name"],
                req.customer_name.strip() if req.customer_name is not None else row["customer_name"],
                new_width,
                max(1, req.quantity) if req.quantity is not None else row["quantity"],
                req.status if req.status is not None else row["status"],
                json.dumps(new_spec, ensure_ascii=False),
                json.dumps(new_holes, ensure_ascii=False),
                req.notes.strip() if req.notes is not None else row["notes"],
                utc_now(),
                drawing_id,
            ),
        )
    return {"ok": True, "id": drawing_id, "code": row["code"]}


@app.delete("/api/drawings/{drawing_id}")
def delete_drawing(drawing_id: int, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM drawings WHERE id = ?", (drawing_id,))
    return {"ok": True}


@app.get("/api/drawings/{drawing_id}/export/{fmt}")
def export_drawing(drawing_id: int, fmt: str, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM drawings WHERE id = ?", (drawing_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="نقشه یافت نشد")

    spec = json.loads(row["spec_json"])
    holes = json.loads(row["holes_json"])
    geom = build_geometry(spec, row["width_mm"], holes)
    fname = f"{row['code']}"

    if fmt == "dxf":
        data = export_drawing_dxf(geom, label=row["code"])
        return Response(data, media_type="application/dxf", headers={"Content-Disposition": f'attachment; filename="{fname}.dxf"'})
    if fmt == "dwg":
        dxf_data = export_drawing_dxf(geom, label=row["code"])
        dwg_data = convert_dxf_to_dwg(dxf_data)
        if not dwg_data:
            raise HTTPException(status_code=400, detail="ODA File Converter روی این سیستم نصب نیست؛ لطفاً فایل DXF را دانلود کنید (مستقیماً در اتوکد 2026 باز می‌شود).")
        return Response(dwg_data, media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{fname}.dwg"'})
    if fmt in ("pdf", "png"):
        data = export_drawing_image(
            geom,
            fmt=fmt,
            title=f"{row['code']} - W={row['width_mm']}mm - Qty: x{row['quantity']}",
            subtitle=f"L={geom.centerline_length_mm}mm | Holes={geom.hole_report.get('count', 0)}",
        )
        media = "application/pdf" if fmt == "pdf" else "image/png"
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{fname}.{fmt}"'})
    if fmt == "svg":
        return Response(export_drawing_svg(geom), media_type="image/svg+xml")
    raise HTTPException(status_code=400, detail="فرمت نامعتبر است")


# ---------------- Nesting ----------------

def _largest_zone_dims(sheet_w: float, sheet_h: float, margin_mm: float, gap_mm: float, split_x_mm: float | None) -> tuple[float, float]:
    if split_x_mm and margin_mm < split_x_mm < sheet_w - margin_mm:
        z1_w = (split_x_mm - gap_mm / 2.0) - margin_mm
        z2_w = (sheet_w - margin_mm) - (split_x_mm + gap_mm / 2.0)
        zw = max(z1_w, z2_w)
    else:
        zw = sheet_w - 2.0 * margin_mm
    zh = sheet_h - 2.0 * margin_mm
    return zw, zh


def _fits_in_sheet(geom: PieceGeometry, sheet_w: float, sheet_h: float, margin: float, split_x: float | None, gap_mm: float = 4.0) -> bool:
    zw, zh = _largest_zone_dims(sheet_w, sheet_h, margin, gap_mm, split_x)
    ml, ms = piece_mrr_dims(geom)
    return ml <= max(zw, zh) - gap_mm - 2.0 and ms <= min(zw, zh) - gap_mm - 2.0


def _serialize_geom(geom: PieceGeometry) -> dict[str, Any]:
    return {
        "primitives": [{"kind": p.kind, "data": p.data} for p in geom.primitives],
        "holes": geom.holes,
        "cutouts": [{"kind": p.kind, "data": p.data} for p in geom.cutouts],
        "polygon_coords": geom.polygon_coords,
        "centerline_length_mm": geom.centerline_length_mm,
        "outer_length_mm": geom.outer_length_mm,
        "width_mm": geom.width_mm,
        "label_pos": list(geom.label_pos) if geom.label_pos else None,
    }


def _deserialize_geom(d: dict[str, Any]) -> PieceGeometry:
    lp = d.get("label_pos")
    return PieceGeometry(
        primitives=[Primitive(p["kind"], p["data"]) for p in d["primitives"]],
        holes=[tuple(h) for h in d["holes"]],
        cutouts=[Primitive(p["kind"], p["data"]) for p in d.get("cutouts", [])],
        polygon_coords=[tuple(pt) for pt in d["polygon_coords"]],
        centerline_length_mm=d["centerline_length_mm"],
        outer_length_mm=d["outer_length_mm"],
        width_mm=d["width_mm"],
        label_pos=tuple(lp) if lp else None,
    )


def _resolve_item_pieces(
    it: NestItemReq,
    r: Any,
    sheet_w: float,
    sheet_h: float,
    margin_mm: float,
    split_x_mm: float | None,
    gap_mm: float = 4.0,
    default_auto_split: bool = False,
    default_prefer_straight: bool = True,
    default_allowance: float = 0.0,
    default_notch: float = 0.0,
    default_numbering: bool = True,
    label_prefix: str = "",
) -> tuple[list[tuple[PieceGeometry, str]], int, str, int]:
    """Resolve one NestItemReq into ([(PieceGeometry, label), ...], base_splits, note, actual_parts)."""
    numbering = default_numbering if it.numbering is None else it.numbering

    def _fmt_lbl(idx: int) -> str:
        if not numbering:
            return ""
        return f"{label_prefix}-{idx}" if label_prefix else str(idx)

    if it.split_mode == "user_dxf":
        if not it.dxf_text or not it.dxf_text.strip():
            raise GeometryError(f"برای نقشه {r['code']} فایل DXF خردشده بارگذاری نشده است.")
        extracted = parse_presplit_dxf(it.dxf_text.encode("utf-8"))
        out = [(ex["geom"], _fmt_lbl(idx)) for idx, ex in enumerate(extracted, start=1)]
        return out, 1, f"نقشه {r['code']}: {len(out)} تکه از فایل DXF کاربر", len(out)

    spec = json.loads(r["spec_json"])
    holes = json.loads(r["holes_json"])
    base_splits = get_spec_splits(spec)

    auto_split = default_auto_split if it.auto_split_oversized is None else it.auto_split_oversized
    prefer_straight = default_prefer_straight if it.prefer_straight_cuts is None else it.prefer_straight_cuts
    allowance = default_allowance if it.joint_allowance_mm is None else it.joint_allowance_mm
    notch = default_notch if it.joint_notch_diam_mm is None else it.joint_notch_diam_mm

    mode = it.split_mode
    raw_parts = int(it.split_parts)

    if mode == "none" and raw_parts <= 1:
        geom = build_geometry(spec, r["width_mm"], holes)
        return [(geom, "")], base_splits, "", 1

    zw, zh = _largest_zone_dims(sheet_w, sheet_h, margin_mm, gap_mm, split_x_mm)

    # Adaptive variable-length split when user selects auto-optimal (split_parts <= 0)
    # or when auto_split_oversized is active and piece doesn't fit intact
    if raw_parts <= 0 or (raw_parts == 1 and auto_split):
        sub_specs = split_spec_adaptive(
            spec,
            r["width_mm"],
            zone_w=zw,
            zone_h=zh,
            gap_mm=gap_mm,
            prefer_straight=prefer_straight,
            joint_allowance_mm=allowance,
            joint_notch_diam_mm=notch,
            holes_cfg=holes,
        )
        if len(sub_specs) > 1:
            out = [(build_geometry(sub_s, r["width_mm"], holes), _fmt_lbl(p_idx + 1)) for p_idx, sub_s in enumerate(sub_specs)]
            return out, base_splits, f"نقشه {r['code']}: تقسیم هوشمند بهینه به {len(out)} تکه با طول متغیر", len(out)
        geom = build_geometry(spec, r["width_mm"], holes)
        return [(geom, "")], base_splits, f"نقشه {r['code']}: یکپارچه و بهینه روی ورق جا می‌شود", 1

    if raw_parts > 1:
        sub_specs = split_spec_into_parts(
            spec,
            r["width_mm"],
            raw_parts,
            prefer_straight=prefer_straight,
            joint_allowance_mm=allowance,
            joint_notch_diam_mm=notch,
            holes_cfg=holes,
        )
        # Safety net: if any manually-split part is still too big for the sheet and auto_split is ON, adaptively sub-split it!
        final_specs: list[dict[str, Any]] = []
        for sub_s in sub_specs:
            g_test = build_geometry(sub_s, r["width_mm"], {"enabled": False})
            if auto_split and not _fits_in_sheet(g_test, sheet_w, sheet_h, margin_mm, split_x_mm, gap_mm):
                final_specs.extend(
                    split_spec_adaptive(
                        sub_s, r["width_mm"], zone_w=zw, zone_h=zh, gap_mm=gap_mm,
                        prefer_straight=prefer_straight, joint_allowance_mm=allowance, joint_notch_diam_mm=notch,
                    )
                )
            else:
                final_specs.append(sub_s)
        out = [(build_geometry(sub_s, r["width_mm"], holes), _fmt_lbl(p_idx + 1)) for p_idx, sub_s in enumerate(final_specs)]
        return out, base_splits, f"نقشه {r['code']}: {len(out)} تکه", len(out)

    geom = build_geometry(spec, r["width_mm"], holes)
    return [(geom, "")], base_splits, "", 1


def _compute_nesting_plan(req: NestRunReq) -> dict[str, Any]:
    if not req.items and not req.dxf_files:
        raise HTTPException(status_code=400, detail="حداقل یک نقشه از آرشیو یا یک فایل DXF انتخاب کنید.")

    row_map: dict[int, Any] = {}
    if req.items:
        ids = list({it.drawing_id for it in req.items})
        placeholders = ",".join("?" for _ in ids)
        with get_conn() as conn:
            rows = conn.execute(f"SELECT * FROM drawings WHERE id IN ({placeholders})", ids).fetchall()
        row_map = {r["id"]: r for r in rows}

    # Count how many split/DXF groups have numbering enabled:
    # If >= 2 groups are numbered, label them L1-1, L1-2... and L2-1, L2-2...
    # If only 1 group is numbered, label it 1, 2, 3...
    numbered_groups: list[tuple[str, int]] = []
    for idx, it in enumerate(req.items):
        num_on = req.numbering if it.numbering is None else it.numbering
        is_split = (it.split_mode in ("system", "user_dxf")) or (it.split_parts > 1)
        if is_split and num_on:
            numbered_groups.append(("item", idx))
    for idx, df in enumerate(req.dxf_files):
        if df.numbering:
            numbered_groups.append(("dxf", idx))

    use_group_prefix = len(numbered_groups) >= 2
    prefix_map: dict[tuple[str, int], str] = {}
    if use_group_prefix:
        for grp_num, key in enumerate(numbered_groups, start=1):
            prefix_map[key] = f"L{grp_num}"

    pieces_map: dict[int, PieceGeometry] = {}
    part_specs_serialized: dict[str, Any] = {}
    nest_items: list[dict[str, Any]] = []
    split_notes: list[str] = []
    plan: list[dict[str, Any]] = []
    next_pid = 1

    try:
        for idx, it in enumerate(req.items):
            r = row_map.get(it.drawing_id)
            if not r:
                raise HTTPException(status_code=404, detail=f"نقشه با شناسه {it.drawing_id} یافت نشد")
            lbl_prefix = prefix_map.get(("item", idx), "")
            resolved, base_splits, note, actual_parts = _resolve_item_pieces(
                it,
                r,
                req.sheet_width_mm,
                req.sheet_height_mm,
                req.margin_mm,
                req.split_x_mm,
                gap_mm=req.gap_mm,
                default_auto_split=req.auto_split_oversized,
                default_prefer_straight=req.prefer_straight_cuts,
                default_allowance=req.joint_allowance_mm,
                default_notch=req.joint_notch_diam_mm,
                default_numbering=req.numbering,
                label_prefix=lbl_prefix,
            )
            if note:
                split_notes.append(note)
            for geom, code_lbl in resolved:
                pid = next_pid
                next_pid += 1
                pieces_map[pid] = geom
                part_specs_serialized[str(pid)] = _serialize_geom(geom)
                nest_items.append({"drawing_id": pid, "code": code_lbl, "quantity": it.quantity * base_splits})
            plan.append(
                {
                    "drawing_id": r["id"],
                    "code": r["code"],
                    "name": r["name"],
                    "customer_name": r["customer_name"],
                    "split_mode": it.split_mode,
                    "suggested_parts": actual_parts,
                    "quantity": it.quantity,
                    "total_cut_pieces": actual_parts * it.quantity * base_splits,
                    "label_prefix": lbl_prefix or ("1, 2, ..." if (("item", idx) in numbered_groups and actual_parts > 1) else "بدون شماره"),
                }
            )

        for idx, df in enumerate(req.dxf_files):
            extracted = parse_presplit_dxf(df.dxf_text.encode("utf-8"))
            lbl_prefix = prefix_map.get(("dxf", idx), "")
            qty = max(1, int(df.quantity))
            for p_idx, ex in enumerate(extracted, start=1):
                pid = next_pid
                next_pid += 1
                geom = ex["geom"]
                pieces_map[pid] = geom
                part_specs_serialized[str(pid)] = _serialize_geom(geom)
                code_lbl = (f"{lbl_prefix}-{p_idx}" if lbl_prefix else str(p_idx)) if df.numbering else ""
                nest_items.append({"drawing_id": pid, "code": code_lbl, "quantity": qty})
            split_notes.append(f"فایل {df.filename}: {len(extracted)} قطعه × ضریب {qty}")
            plan.append(
                {
                    "drawing_id": None,
                    "code": df.filename,
                    "name": f"فایل DXF ({len(extracted)} قطعه مستقل)",
                    "customer_name": "فایل DXF",
                    "split_mode": "dxf_file",
                    "suggested_parts": len(extracted),
                    "quantity": qty,
                    "total_cut_pieces": len(extracted) * qty,
                    "label_prefix": lbl_prefix or ("1, 2, ..." if df.numbering else "بدون شماره"),
                }
            )

        result = nest_pieces(
            items=nest_items,
            pieces_map=pieces_map,
            sheet_width_mm=req.sheet_width_mm,
            sheet_height_mm=req.sheet_height_mm,
            margin_mm=req.margin_mm,
            gap_mm=req.gap_mm,
            split_x_mm=req.split_x_mm,
            allow_oversized_skip=True,
        )
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result["split_x_mm"] = req.split_x_mm
    result["custom_pieces"] = part_specs_serialized
    result["options"] = {
        "margin_mm": req.margin_mm,
        "auto_split_oversized": req.auto_split_oversized,
        "prefer_straight_cuts": req.prefer_straight_cuts,
        "joint_allowance_mm": req.joint_allowance_mm,
        "joint_notch_diam_mm": req.joint_notch_diam_mm,
        "numbering": req.numbering,
    }
    svgs = export_nesting_svg(result["sheets"], pieces_map, req.sheet_width_mm, req.sheet_height_mm, req.split_x_mm)
    return {"result": result, "svgs": svgs, "split_notes": split_notes, "plan": plan}


@app.post("/api/nesting/preview-item")
def preview_nest_item(req: NestPreviewItemReq, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        r = conn.execute("SELECT * FROM drawings WHERE id = ?", (req.item.drawing_id,)).fetchone()
    if not r:
        raise HTTPException(status_code=404, detail="نقشه یافت نشد")
    try:
        resolved, _base_splits, note, _actual = _resolve_item_pieces(
            req.item, r, req.sheet_width_mm, req.sheet_height_mm, req.margin_mm, req.split_x_mm
        )
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    parts = []
    for idx, (geom, lbl) in enumerate(resolved, start=1):
        parts.append(
            {
                "index": idx,
                "code": lbl or f"تکه {idx}",
                "centerline_length_mm": geom.centerline_length_mm,
                "width_mm": geom.width_mm,
                "holes_count": len(geom.holes),
                "svg": export_drawing_svg(geom),
            }
        )
    return {"drawing_id": r["id"], "drawing_code": r["code"], "part_count": len(parts), "note": note, "parts": parts}


@app.post("/api/nesting/inspect-dxf")
def inspect_nesting_dxf(req: InspectDxfReq, _user: dict[str, Any] = Depends(get_current_user)):
    try:
        extracted = parse_presplit_dxf(req.dxf_text.encode("utf-8"))
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"filename": req.filename, "part_count": len(extracted)}


@app.post("/api/nesting/optimize")
def optimize_nesting(req: NestRunReq, _user: dict[str, Any] = Depends(get_current_user)):
    """Compute optimal split counts and live sheet preview WITHOUT saving to database."""
    computed = _compute_nesting_plan(req)
    result = computed["result"]
    return {
        "sheet_count": result["sheet_count"],
        "waste_percent": result["waste_percent"],
        "sheets": result["sheets"],
        "svgs": computed["svgs"],
        "split_notes": computed["split_notes"],
        "plan": computed["plan"],
        "oversized_pieces": result.get("oversized_pieces", []),
    }


@app.post("/api/nesting/run")
def run_nesting(req: NestRunReq, user: dict[str, Any] = Depends(get_current_user)):
    computed = _compute_nesting_plan(req)
    result = computed["result"]
    svgs = computed["svgs"]
    split_notes = computed["split_notes"]
    plan = computed["plan"]

    with get_conn() as conn:
        if req.edit_job_id:
            existing = conn.execute("SELECT id FROM nesting_jobs WHERE id = ?", (req.edit_job_id,)).fetchone()
            if not existing:
                raise HTTPException(status_code=404, detail="شیت چیدمان برای ویرایش یافت نشد")
            conn.execute(
                """
                UPDATE nesting_jobs
                SET name=?, sheet_width_mm=?, sheet_height_mm=?, gap_mm=?, items_json=?, result_json=?, waste_percent=?, sheet_count=?
                WHERE id=?
                """,
                (
                    req.name.strip() or "شیت برش لیزر",
                    req.sheet_width_mm,
                    req.sheet_height_mm,
                    req.gap_mm,
                    json.dumps([it.model_dump() for it in req.items], ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    result["waste_percent"],
                    result["sheet_count"],
                    req.edit_job_id,
                ),
            )
            job_id = req.edit_job_id
        else:
            cur = conn.execute(
                """
                INSERT INTO nesting_jobs
                (name, sheet_width_mm, sheet_height_mm, gap_mm, items_json, result_json, waste_percent, sheet_count, created_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    req.name.strip() or "شیت برش لیزر",
                    req.sheet_width_mm,
                    req.sheet_height_mm,
                    req.gap_mm,
                    json.dumps([it.model_dump() for it in req.items], ensure_ascii=False),
                    json.dumps(result, ensure_ascii=False),
                    result["waste_percent"],
                    result["sheet_count"],
                    user.get("username", "guest"),
                    utc_now(),
                ),
            )
            job_id = cur.lastrowid

    return {
        "job_id": job_id,
        "sheet_count": result["sheet_count"],
        "waste_percent": result["waste_percent"],
        "sheets": result["sheets"],
        "svgs": svgs,
        "split_notes": split_notes,
        "plan": plan,
        "oversized_pieces": result.get("oversized_pieces", []),
    }


@app.post("/api/nesting/run-dxf")
def run_nesting_from_dxf(req: NestDxfReq, user: dict[str, Any] = Depends(get_current_user)):
    try:
        extracted = parse_presplit_dxf(req.dxf_text.encode("utf-8"))
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    pieces_map: dict[int, PieceGeometry] = {}
    custom_pieces: dict[str, Any] = {}
    nest_items: list[dict[str, Any]] = []
    for idx, item in enumerate(extracted, start=1):
        pieces_map[idx] = item["geom"]
        custom_pieces[str(idx)] = _serialize_geom(item["geom"])
        nest_items.append({"drawing_id": idx, "code": str(idx) if req.numbering else "", "quantity": max(1, req.quantity)})

    try:
        result = nest_pieces(
            items=nest_items,
            pieces_map=pieces_map,
            sheet_width_mm=req.sheet_width_mm,
            sheet_height_mm=req.sheet_height_mm,
            margin_mm=req.margin_mm,
            gap_mm=req.gap_mm,
            split_x_mm=req.split_x_mm,
            allow_oversized_skip=True,
        )
    except GeometryError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result["split_x_mm"] = req.split_x_mm
    result["custom_pieces"] = custom_pieces
    svgs = export_nesting_svg(result["sheets"], pieces_map, req.sheet_width_mm, req.sheet_height_mm, req.split_x_mm)

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO nesting_jobs
            (name, sheet_width_mm, sheet_height_mm, gap_mm, items_json, result_json, waste_percent, sheet_count, created_by, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                req.name.strip() or "شیت از DXF خردشده",
                req.sheet_width_mm,
                req.sheet_height_mm,
                req.gap_mm,
                json.dumps({"source": "presplit_dxf", "parts": len(extracted), "quantity": req.quantity}),
                json.dumps(result, ensure_ascii=False),
                result["waste_percent"],
                result["sheet_count"],
                user.get("username", "guest"),
                utc_now(),
            ),
        )
        job_id = cur.lastrowid

    return {
        "job_id": job_id,
        "extracted_parts": len(extracted),
        "sheet_count": result["sheet_count"],
        "waste_percent": result["waste_percent"],
        "sheets": result["sheets"],
        "svgs": svgs,
    }


@app.get("/api/nesting/jobs")
def list_nesting_jobs(
    page: int = 1,
    page_size: int = 10,
    _user: dict[str, Any] = Depends(get_current_user),
):
    page = max(1, page)
    page_size = max(1, min(100, page_size))
    with get_conn() as conn:
        total = conn.execute("SELECT COUNT(*) FROM nesting_jobs").fetchone()[0]
        total_pages = max(1, (total + page_size - 1) // page_size)
        offset = (page - 1) * page_size
        rows = conn.execute(
            "SELECT id, name, sheet_width_mm, sheet_height_mm, gap_mm, waste_percent, sheet_count, created_by, created_at FROM nesting_jobs ORDER BY id DESC LIMIT ? OFFSET ?",
            (page_size, offset),
        ).fetchall()
    return {
        "items": [dict(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@app.get("/api/nesting/jobs/{job_id}")
def get_nesting_job(job_id: int, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        job = conn.execute("SELECT * FROM nesting_jobs WHERE id = ?", (job_id,)).fetchone()
        if not job:
            raise HTTPException(status_code=404, detail="شیت چیدمان یافت نشد")
        result = json.loads(job["result_json"])
        pieces_map: dict[int, PieceGeometry] = {}
        if result.get("custom_pieces"):
            for k, v in result["custom_pieces"].items():
                pieces_map[int(k)] = _deserialize_geom(v)
        else:
            drawing_ids = list({p["drawing_id"] for s in result["sheets"] for p in s["placements"]})
            placeholders = ",".join("?" for _ in drawing_ids)
            rows = conn.execute(f"SELECT * FROM drawings WHERE id IN ({placeholders})", drawing_ids).fetchall()
            for r in rows:
                pieces_map[r["id"]] = build_geometry(json.loads(r["spec_json"]), r["width_mm"], json.loads(r["holes_json"]))

    split_x = result.get("split_x_mm")
    svgs = export_nesting_svg(result["sheets"], pieces_map, job["sheet_width_mm"], job["sheet_height_mm"], split_x)
    return {
        "job_id": job["id"],
        "name": job["name"],
        "sheet_width_mm": job["sheet_width_mm"],
        "sheet_height_mm": job["sheet_height_mm"],
        "gap_mm": job["gap_mm"],
        "split_x_mm": split_x,
        "options": result.get("options", {}),
        "items": json.loads(job["items_json"]),
        "sheet_count": job["sheet_count"],
        "waste_percent": job["waste_percent"],
        "sheets": result["sheets"],
        "svgs": svgs,
    }


@app.delete("/api/nesting/jobs/{job_id}")
def delete_nesting_job(job_id: int, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        conn.execute("DELETE FROM nesting_jobs WHERE id = ?", (job_id,))
    return {"ok": True}


@app.get("/api/nesting/jobs/{job_id}/export/{fmt}")
def export_nesting(job_id: int, fmt: str, _user: dict[str, Any] = Depends(get_current_user)):
    with get_conn() as conn:
        job = conn.execute("SELECT * FROM nesting_jobs WHERE id = ?", (job_id,)).fetchone()
        if not job:
            raise HTTPException(status_code=404, detail="شیت چیدمان یافت نشد")
        result = json.loads(job["result_json"])
        pieces_map: dict[int, PieceGeometry] = {}
        if result.get("custom_pieces"):
            for k, v in result["custom_pieces"].items():
                pieces_map[int(k)] = _deserialize_geom(v)
        else:
            drawing_ids = list({p["drawing_id"] for s in result["sheets"] for p in s["placements"]})
            placeholders = ",".join("?" for _ in drawing_ids)
            rows = conn.execute(f"SELECT * FROM drawings WHERE id IN ({placeholders})", drawing_ids).fetchall()
            for r in rows:
                pieces_map[r["id"]] = build_geometry(json.loads(r["spec_json"]), r["width_mm"], json.loads(r["holes_json"]))

    split_x = result.get("split_x_mm")
    fname = f"sheet_{job_id}"

    if fmt == "dxf":
        data = export_nesting_dxf(result["sheets"], pieces_map, job["sheet_width_mm"], job["sheet_height_mm"], split_x)
        return Response(data, media_type="application/dxf", headers={"Content-Disposition": f'attachment; filename="{fname}.dxf"'})
    if fmt == "dwg":
        dxf_data = export_nesting_dxf(result["sheets"], pieces_map, job["sheet_width_mm"], job["sheet_height_mm"], split_x)
        dwg_data = convert_dxf_to_dwg(dxf_data)
        if not dwg_data:
            raise HTTPException(status_code=400, detail="ODA File Converter نصب نیست؛ از فایل DXF استفاده کنید.")
        return Response(dwg_data, media_type="application/octet-stream", headers={"Content-Disposition": f'attachment; filename="{fname}.dwg"'})
    if fmt in ("pdf", "png"):
        data = export_nesting_image(
            result["sheets"],
            pieces_map,
            job["sheet_width_mm"],
            job["sheet_height_mm"],
            fmt=fmt,
            title=f"Nesting #{job_id}",
            split_x=split_x,
        )
        media = "application/pdf" if fmt == "pdf" else "image/png"
        return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{fname}.{fmt}"'})
    raise HTTPException(status_code=400, detail="فرمت نامعتبر است")
