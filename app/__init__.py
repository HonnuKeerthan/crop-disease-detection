"""Flask application factory."""
import hmac
import os
import secrets
from pathlib import Path

from flask import Flask, abort, render_template, request, session

BASE_DIR = Path(__file__).resolve().parent.parent


def _secret_key():
    """Use SECRET_KEY from the environment, or create one once and keep it in database/secret.key."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key
    path = BASE_DIR / "database" / "secret.key"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_hex(32))
    return path.read_text().strip()


def csrf_token():
    if "_csrf" not in session:
        session["_csrf"] = secrets.token_hex(16)
    return session["_csrf"]


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=_secret_key(),
        DATABASE=str(BASE_DIR / "database" / "app.db"),
        UPLOAD_FOLDER=str(BASE_DIR / "app" / "static" / "uploads"),
        MAX_CONTENT_LENGTH=8 * 1024 * 1024,  # 8 MB upload limit
        ALLOWED_EXTENSIONS={"jpg", "jpeg", "png"},
        MIN_CONFIDENCE=60.0,  # below this, the result page warns the user
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
    )
    if test_config:
        app.config.update(test_config)
    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    Path(app.config["DATABASE"]).parent.mkdir(parents=True, exist_ok=True)

    from . import database
    database.init_app(app)

    from .auth import bp as auth_bp, login_manager
    from .routes import bp as main_bp
    login_manager.init_app(app)
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    app.jinja_env.globals["csrf_token"] = csrf_token

    @app.before_request
    def protect_from_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf_token") or request.headers.get("X-CSRFToken") or ""
            expected = session.get("_csrf", "")
            if not expected or not hmac.compare_digest(sent.encode(), expected.encode()):
                abort(400, "Your session expired. Please go back, refresh the page and try again.")

    def error_page(code, title, message):
        return render_template("error.html", code=code, title=title, message=message), code

    @app.errorhandler(400)
    def bad_request(e):
        return error_page(400, "Request not accepted", getattr(e, "description", "Bad request."))

    @app.errorhandler(404)
    def not_found(e):
        return error_page(404, "Page not found", "That page does not exist, or it belongs to another account.")

    @app.errorhandler(413)
    def too_large(e):
        return error_page(413, "Image too large", "The image is larger than 8 MB. Choose a smaller JPG or PNG.")

    @app.errorhandler(500)
    def server_error(e):
        return error_page(500, "Something went wrong", "An unexpected error occurred. Check the terminal for details.")

    return app
