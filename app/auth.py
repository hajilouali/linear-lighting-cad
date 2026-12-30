import secrets
from pathlib import Path
from typing import Any

from fastapi import Cookie, Header, HTTPException

from app.db import get_conn, get_setting, utc_now, verify_password

GUEST_USER = {
    "id": None,
    "username": "guest",
    "display_name": "اپراتور آزاد",
    "role": "admin",
}


def is_auth_enabled(db_path: Path | None = None) -> bool:
    return get_setting("auth_enabled", "0", db_path) == "1"


def authenticate_user(username: str, password: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT id, username, display_name, role, password_hash, salt, active FROM users WHERE username = ?",
            (username.strip(),),
        ).fetchone()
        if not row or not row["active"]:
            return None
        if not verify_password(password, row["password_hash"], row["salt"]):
            return None
        token = secrets.token_urlsafe(32)
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, row["id"], utc_now()),
        )
        return {
            "token": token,
            "user": {
                "id": row["id"],
                "username": row["username"],
                "display_name": row["display_name"],
                "role": row["role"],
            },
        }


def get_user_by_token(token: str | None, db_path: Path | None = None) -> dict[str, Any] | None:
    if not token:
        return None
    with get_conn(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.role, u.active
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        if not row or not row["active"]:
            return None
        return {
            "id": row["id"],
            "username": row["username"],
            "display_name": row["display_name"],
            "role": row["role"],
        }


def revoke_session(token: str | None, db_path: Path | None = None) -> None:
    if not token:
        return
    with get_conn(db_path) as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def get_current_user(
    authorization: str | None = Header(default=None),
    session_token: str | None = Cookie(default=None),
) -> dict[str, Any]:
    token = session_token
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    user = get_user_by_token(token)
    if user:
        return user

    if not is_auth_enabled():
        return GUEST_USER

    raise HTTPException(status_code=401, detail="ورود به برنامه الزامی است")


def require_admin(user: dict[str, Any]) -> None:
    if is_auth_enabled() and user.get("role") != "admin":
        raise HTTPException(status_code=403, detail="فقط مدیر سیستم دسترسی به این بخش را دارد")
