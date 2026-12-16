"""Pages and actions: home, detect, result, dashboard, history, delete, report."""
import json
import logging
import uuid
from datetime import datetime
from pathlib import Path

from flask import (Blueprint, abort, current_app, flash, redirect, render_template,
                   request, send_file, send_from_directory, url_for)
from flask_login import current_user, login_required
from PIL import Image

from ml.predictor import ModelNotFoundError, get_predictor

from .database import get_db
from .disease_info import DISCLAIMER, describe_class, get_disease
from .report import build_report

bp = Blueprint("main", __name__)
log = logging.getLogger(__name__)


# ---------- helpers ----------
def _upload_dir():
    return Path(current_app.config["UPLOAD_FOLDER"])


def _allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in current_app.config["ALLOWED_EXTENSIONS"]


def _own_prediction_or_404(pid):
    row = get_db().execute(
        "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (pid, current_user.id)
    ).fetchone()
    if row is None:
        abort(404)
    return row


def _remove_image(filename):
    try:
        (_upload_dir() / filename).unlink(missing_ok=True)
    except OSError:
        log.warning("Could not delete %s", filename)


# ---------- public pages ----------
@bp.route("/")
def home():
    return render_template("home.html")


@bp.route("/about")
def about():
    return render_template("about.html")


@bp.route("/image/<filename>")
@login_required
def image(filename):
    """Serve an uploaded image only to the user who uploaded it."""
    owns = get_db().execute(
        "SELECT 1 FROM predictions WHERE image_filename = ? AND user_id = ?", (filename, current_user.id)
    ).fetchone()
    if not owns:
        abort(404)
    return send_from_directory(_upload_dir(), filename)


# ---------- detection ----------
@bp.route("/detect")
@login_required
def detect():
    return render_template("detect.html", max_mb=current_app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024))


@bp.post("/detect")
@login_required
def detect_post():
    file = request.files.get("image")
    if file is None or file.filename == "":
        flash("Choose a leaf image first.", "error")
        return redirect(url_for("main.detect"))
    if not _allowed(file.filename):
        flash("Unsupported file type. Upload a JPG, JPEG or PNG image.", "error")
        return redirect(url_for("main.detect"))

    # Never trust the uploaded filename: store under a random name with a validated extension.
    ext = file.filename.rsplit(".", 1)[1].lower()
    stored_name = f"{uuid.uuid4().hex}.{ext}"
    path = _upload_dir() / stored_name
    file.save(path)

    try:  # confirm the bytes really are a JPEG or PNG image
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            if im.format not in ("JPEG", "PNG"):
                raise ValueError("unsupported image format")
    except Exception:
        _remove_image(stored_name)
        flash("That file is not a valid JPG or PNG image.", "error")
        return redirect(url_for("main.detect"))

    try:
        predictions = get_predictor().predict(path)
    except ModelNotFoundError as exc:
        _remove_image(stored_name)
        flash(str(exc), "error")
        return redirect(url_for("main.detect"))
    except Exception:
        log.exception("Prediction failed")
        _remove_image(stored_name)
        flash("The model could not analyze this image. Try another photo.", "error")
        return redirect(url_for("main.detect"))

    top3 = []
    for p in predictions:
        crop, disease, healthy = describe_class(p["class_key"], p["class_name"])
        top3.append({"class_key": p["class_key"], "crop": crop, "disease": disease,
                     "is_healthy": healthy, "confidence": round(p["confidence"], 2)})
    best = top3[0]

    db = get_db()
    cur = db.execute(
        """INSERT INTO predictions
           (user_id, image_filename, class_key, predicted_disease, crop, is_healthy,
            confidence, top_predictions, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (current_user.id, stored_name, best["class_key"], best["disease"], best["crop"],
         int(best["is_healthy"]), best["confidence"], json.dumps(top3),
         datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    )
    db.commit()
    return redirect(url_for("main.result", pid=cur.lastrowid))


@bp.route("/result/<int:pid>")
@login_required
def result(pid):
    row = _own_prediction_or_404(pid)
    return render_template(
        "result.html", row=row, info=get_disease(row["class_key"]),
        top=json.loads(row["top_predictions"]), disclaimer=DISCLAIMER,
        low_confidence=row["confidence"] < current_app.config["MIN_CONFIDENCE"],
    )


@bp.route("/report/<int:pid>")
@login_required
def report(pid):
    row = _own_prediction_or_404(pid)
    pdf = build_report(row, get_disease(row["class_key"]), _upload_dir() / row["image_filename"])
    return send_file(pdf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"crop-report-{pid}.pdf")


# ---------- dashboard and history ----------
@bp.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    uid = current_user.id
    totals = db.execute(
        """SELECT COUNT(*) AS total,
                  COALESCE(SUM(is_healthy), 0) AS healthy,
                  COALESCE(SUM(1 - is_healthy), 0) AS infected,
                  COALESCE(AVG(confidence), 0) AS avg_conf
           FROM predictions WHERE user_id = ?""", (uid,)
    ).fetchone()
    by_disease = db.execute(
        """SELECT crop, predicted_disease, COUNT(*) AS n FROM predictions
           WHERE user_id = ? AND is_healthy = 0
           GROUP BY crop, predicted_disease ORDER BY n DESC LIMIT 6""", (uid,)
    ).fetchall()
    recent = db.execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC LIMIT 8", (uid,)
    ).fetchall()
    return render_template("dashboard.html", totals=totals, by_disease=by_disease, recent=recent)


@bp.route("/history")
@login_required
def history():
    rows = get_db().execute(
        "SELECT * FROM predictions WHERE user_id = ? ORDER BY id DESC", (current_user.id,)
    ).fetchall()
    return render_template("history.html", rows=rows)


@bp.post("/delete/<int:pid>")
@login_required
def delete(pid):
    row = _own_prediction_or_404(pid)
    db = get_db()
    db.execute("DELETE FROM predictions WHERE id = ? AND user_id = ?", (pid, current_user.id))
    db.commit()
    _remove_image(row["image_filename"])
    flash("Prediction deleted.", "success")
    return redirect(request.form.get("back") if request.form.get("back", "").startswith("/") and
                    not request.form.get("back", "").startswith("//") else url_for("main.history"))


@bp.post("/clear-history")
@login_required
def clear_history():
    db = get_db()
    files = [r["image_filename"] for r in db.execute(
        "SELECT image_filename FROM predictions WHERE user_id = ?", (current_user.id,))]
    db.execute("DELETE FROM predictions WHERE user_id = ?", (current_user.id,))
    db.commit()
    for name in files:
        _remove_image(name)
    flash("All prediction history deleted.", "success")
    return redirect(url_for("main.history"))
