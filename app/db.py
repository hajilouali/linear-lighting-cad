import hashlib
import json
import os
import secrets
import sqlite3
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _default_data_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent / "data"
    return Path(__file__).resolve().parent.parent / "data"


DATA_DIR = Path(os.environ.get("AUTOCAD_DATA_DIR", str(_default_data_dir())))
DB_PATH = DATA_DIR / "app.db"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()
    return digest, salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    digest, _ = hash_password(password, salt)
    return secrets.compare_digest(digest, password_hash)


@contextmanager
def get_conn(db_path: Path | None = None):
    path = db_path or DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'operator',
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS llm_providers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                base_url TEXT NOT NULL,
                api_key TEXT NOT NULL DEFAULT '',
                model TEXT NOT NULL,
                is_default INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_usage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                provider_id INTEGER,
                provider_name TEXT NOT NULL,
                model TEXT NOT NULL,
                user_id INTEGER,
                username TEXT NOT NULL DEFAULT 'guest',
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                total_tokens INTEGER NOT NULL DEFAULT 0,
                action TEXT NOT NULL DEFAULT 'design',
                created_at TEXT NOT NULL,
                FOREIGN KEY (provider_id) REFERENCES llm_providers(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS presets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                name TEXT NOT NULL,
                value_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS drawings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                code TEXT NOT NULL,
                name TEXT NOT NULL,
                customer_name TEXT NOT NULL,
                width_mm REAL NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1,
                status TEXT NOT NULL DEFAULT 'draft',
                spec_json TEXT NOT NULL,
                holes_json TEXT NOT NULL,
                notes TEXT NOT NULL DEFAULT '',
                created_by TEXT NOT NULL DEFAULT 'guest',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS nesting_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                sheet_width_mm REAL NOT NULL,
                sheet_height_mm REAL NOT NULL,
                gap_mm REAL NOT NULL,
                items_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                waste_percent REAL NOT NULL,
                sheet_count INTEGER NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'guest',
                created_at TEXT NOT NULL
            );
            """
        )

        # Default app settings
        defaults = {
            "auth_enabled": "0",
            "default_gap_mm": "4",
            "default_margin_mm": "10",
        }
        for k, v in defaults.items():
            conn.execute("INSERT OR IGNORE INTO app_settings (key, value) VALUES (?, ?)", (k, v))

        # Seed default admin user if no users exist
        if conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
            pw_hash, salt = hash_password("admin123")
            conn.execute(
                "INSERT INTO users (username, display_name, role, password_hash, salt, active, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
                ("admin", "مدیر سیستم", "admin", pw_hash, salt, utc_now()),
            )

        # Seed workshop presets if empty
        if conn.execute("SELECT COUNT(*) FROM presets").fetchone()[0] == 0:
            now = utc_now()
            seed_presets: list[tuple[str, str, dict[str, Any]]] = [
                ("width", "عرض ۵۴ میلی‌متر", {"width_mm": 54}),
                ("width", "عرض ۵۷ میلی‌متر", {"width_mm": 57}),
                ("width", "عرض ۶۰ میلی‌متر", {"width_mm": 60}),
                ("width", "عرض ۴۵ میلی‌متر", {"width_mm": 45}),
                ("hole", "سوراخ پیچ ۴ میلی‌متر", {"diameter_mm": 4.0}),
                ("hole", "سوراخ پیچ ۵ میلی‌متر", {"diameter_mm": 5.0}),
                ("hole", "سوراخ پیچ ۶ میلی‌متر", {"diameter_mm": 6.0}),
                ("sheet", "ورق استاندارد ۲۴۰۰×۱۲۰۰ (زون ۱۸۰۰+۶۰۰)", {"width_mm": 2400, "height_mm": 1200, "split_x_mm": 1800, "margin_mm": 10, "gap_mm": 4}),
                ("sheet", "ورق ۲۵۰۰×۱۲۵۰", {"width_mm": 2500, "height_mm": 1250, "split_x_mm": None, "margin_mm": 10, "gap_mm": 4}),
                ("sheet", "ورق ۲۰۰۰×۱۰۰۰", {"width_mm": 2000, "height_mm": 1000, "split_x_mm": None, "margin_mm": 10, "gap_mm": 4}),
            ]
            for cat, name, val in seed_presets:
                conn.execute(
                    "INSERT INTO presets (category, name, value_json, created_at) VALUES (?, ?, ?, ?)",
                    (cat, name, json.dumps(val, ensure_ascii=False), now),
                )


def get_setting(key: str, default: str = "", db_path: Path | None = None) -> str:
    with get_conn(db_path) as conn:
        row = conn.execute("SELECT value FROM app_settings WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else default


def set_setting(key: str, value: str, db_path: Path | None = None) -> None:
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
