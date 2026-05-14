"""
Flask Web Dashboard — ICU Admission Monitoring
Auth: login / logout / register / admin panel
DB:   SQLite (users.db) — user đầu tiên đăng ký tự động là admin
Chạy: python flask_app.py  →  http://localhost:5050
"""

import sqlite3
from datetime import datetime, timezone
from functools import wraps

import requests
from flask import (Flask, flash, jsonify, redirect, render_template,
                   request, url_for)
from flask_login import (LoginManager, UserMixin, current_user, login_required,
                         login_user, logout_user)
from werkzeug.security import check_password_hash, generate_password_hash

# ── App setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "icu-dashboard-secret-key-change-in-prod"

login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message = "Vui lòng đăng nhập để tiếp tục."
login_manager.login_message_category = "warning"

API_BASE = "http://localhost:8000"
DB_PATH  = "users.db"


# ── Database ──────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                username     TEXT    NOT NULL UNIQUE,
                email        TEXT    NOT NULL UNIQUE,
                password     TEXT    NOT NULL,
                role         TEXT    NOT NULL DEFAULT 'user',
                created_at   TEXT    NOT NULL
            )
        """)


# ── User model ────────────────────────────────────────────────────────────────

class User(UserMixin):
    def __init__(self, row):
        self.id         = row["id"]
        self.username   = row["username"]
        self.email      = row["email"]
        self.role       = row["role"]
        self.created_at = row["created_at"]

    def is_admin(self):
        return self.role == "admin"


@login_manager.user_loader
def load_user(user_id):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    return User(row) if row else None


# ── Admin decorator ───────────────────────────────────────────────────────────

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin():
            flash("Bạn không có quyền truy cập trang này.", "danger")
            return redirect(url_for("index"))
        return f(*args, **kwargs)
    return decorated


# ── FastAPI proxy helpers ─────────────────────────────────────────────────────

def api_get(path: str, timeout: int = 5):
    try:
        r = requests.get(f"{API_BASE}{path}", timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.ConnectionError:
        return None, "Không thể kết nối tới API server (port 8000)"
    except requests.exceptions.Timeout:
        return None, "API request timeout"
    except Exception as e:
        return None, str(e)


# ── Auth routes ───────────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def login():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember"))

        with get_db() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ?", (username,)
            ).fetchone()

        if row and check_password_hash(row["password"], password):
            login_user(User(row), remember=remember)
            next_page = request.args.get("next") or url_for("index")
            flash(f"Chào mừng, {row['username']}!", "success")
            return redirect(next_page)

        flash("Tên đăng nhập hoặc mật khẩu không đúng.", "danger")

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    name = current_user.username
    logout_user()
    flash(f"Đã đăng xuất tài khoản {name}.", "info")
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if current_user.is_authenticated:
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email    = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm  = request.form.get("confirm", "")

        errors = []
        if len(username) < 3:
            errors.append("Tên đăng nhập tối thiểu 3 ký tự.")
        if "@" not in email:
            errors.append("Email không hợp lệ.")
        if len(password) < 6:
            errors.append("Mật khẩu tối thiểu 6 ký tự.")
        if password != confirm:
            errors.append("Xác nhận mật khẩu không khớp.")

        if not errors:
            with get_db() as conn:
                existing = conn.execute(
                    "SELECT id FROM users WHERE username = ? OR email = ?",
                    (username, email)
                ).fetchone()
                if existing:
                    errors.append("Tên đăng nhập hoặc email đã tồn tại.")
                else:
                    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
                    role  = "admin" if count == 0 else "user"
                    conn.execute(
                        "INSERT INTO users (username, email, password, role, created_at) VALUES (?,?,?,?,?)",
                        (username, email, generate_password_hash(password),
                         role, datetime.now(timezone.utc).isoformat())
                    )
                    flash(
                        f"Đăng ký thành công! {'(Admin vì là tài khoản đầu tiên)' if role == 'admin' else ''}",
                        "success"
                    )
                    return redirect(url_for("login"))

        for e in errors:
            flash(e, "danger")

    return render_template("register.html")


# ── Admin routes ──────────────────────────────────────────────────────────────

@app.route("/admin")
@login_required
@admin_required
def admin():
    with get_db() as conn:
        users = conn.execute("SELECT * FROM users ORDER BY created_at DESC").fetchall()
    return render_template("admin.html", users=users)


@app.route("/admin/users/<int:uid>/toggle-role", methods=["POST"])
@login_required
@admin_required
def toggle_role(uid: int):
    if uid == current_user.id:
        flash("Không thể thay đổi vai trò của chính mình.", "warning")
        return redirect(url_for("admin"))

    with get_db() as conn:
        row = conn.execute("SELECT role FROM users WHERE id = ?", (uid,)).fetchone()
        if row:
            new_role = "user" if row["role"] == "admin" else "admin"
            conn.execute("UPDATE users SET role = ? WHERE id = ?", (new_role, uid))
            flash(f"Đã đổi vai trò thành {new_role}.", "success")

    return redirect(url_for("admin"))


@app.route("/admin/users/<int:uid>/delete", methods=["POST"])
@login_required
@admin_required
def delete_user(uid: int):
    if uid == current_user.id:
        flash("Không thể xóa tài khoản của chính mình.", "warning")
        return redirect(url_for("admin"))

    with get_db() as conn:
        conn.execute("DELETE FROM users WHERE id = ?", (uid,))
    flash("Đã xóa tài khoản.", "success")
    return redirect(url_for("admin"))


# ── Dashboard routes ──────────────────────────────────────────────────────────

@app.route("/")
@login_required
def index():
    health, err_health = api_get("/health")
    stats_data, _ = api_get("/stats")
    stats = stats_data.get("stats", {}) if stats_data else {}

    top_data, _ = api_get("/top-risk?n=10")
    top_risk = top_data.get("top_risk", []) if top_data else []

    alerts_data, _ = api_get("/alerts?n=15")
    alerts = alerts_data.get("alerts", []) if alerts_data else []

    return render_template(
        "index.html",
        health=health,
        err_health=err_health,
        stats=stats,
        top_risk=top_risk,
        alerts=alerts,
    )


@app.route("/predict/<subject_id>")
@login_required
def predict(subject_id: str):
    data, err = api_get(f"/predict/{subject_id}")
    if err:
        return jsonify({"error": err}), 500
    return jsonify(data)


@app.route("/api/stats")
@login_required
def api_stats():
    data, err = api_get("/stats")
    if err:
        return jsonify({"error": err}), 500
    return jsonify(data)


@app.route("/api/top-risk")
@login_required
def api_top_risk():
    n = request.args.get("n", 10)
    data, err = api_get(f"/top-risk?n={n}")
    if err:
        return jsonify({"error": err}), 500
    return jsonify(data)


@app.route("/api/alerts")
@login_required
def api_alerts():
    n = request.args.get("n", 20)
    data, err = api_get(f"/alerts?n={n}")
    if err:
        return jsonify({"error": err}), 500
    return jsonify(data)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    init_db()
    app.run(host="0.0.0.0", port=5050, debug=True)
