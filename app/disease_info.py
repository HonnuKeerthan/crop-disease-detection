"""Disease knowledge base: loads data/disease_info.json into SQLite and looks entries up."""
import json
from pathlib import Path

from .database import get_db

INFO_FILE = Path(__file__).resolve().parent.parent / "data" / "disease_info.json"

DISCLAIMER = (
    "This tool gives an automated estimate from a single photo and does not replace "
    "professional agricultural advice. Confirm the diagnosis with a local agricultural "
    "extension officer or plant pathologist before applying any treatment, and always "
    "follow product labels and local regulations."
)


def seed_diseases():
    """Insert or refresh every disease entry from the JSON file."""
    entries = json.loads(INFO_FILE.read_text(encoding="utf-8"))
    db = get_db()
    for e in entries:
        db.execute(
            """INSERT OR REPLACE INTO diseases
               (class_key, crop, disease_name, is_healthy, symptoms, causes, treatment, prevention)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (e["class_key"], e["crop"], e["disease_name"], int(e["is_healthy"]),
             json.dumps(e["symptoms"]), e["causes"], json.dumps(e["treatment"]),
             json.dumps(e["prevention"])),
        )
    db.commit()


def get_disease(class_key):
    """Return a dict with parsed lists, or None if the class is unknown."""
    row = get_db().execute("SELECT * FROM diseases WHERE class_key = ?", (class_key,)).fetchone()
    if row is None:
        return None
    info = dict(row)
    for field in ("symptoms", "treatment", "prevention"):
        info[field] = json.loads(info[field])
    info["is_healthy"] = bool(info["is_healthy"])
    return info


def describe_class(class_key, class_name):
    """Crop, disease name and health flag for a class, with a fallback if it is not in the database."""
    info = get_disease(class_key)
    if info:
        return info["crop"], info["disease_name"], info["is_healthy"]
    crop, _, rest = class_name.partition("___")
    return crop.replace("_", " "), rest.replace("_", " ") or class_name, class_name.lower().endswith("healthy")
