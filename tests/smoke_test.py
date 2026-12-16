"""End-to-end smoke test of the web app (no TensorFlow needed: the model is replaced by a fake).

Run from the project root:   python -m unittest tests.smoke_test -v
"""
import io
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from app import create_app


class FakePredictor:
    def predict(self, image_path, top_k=3):
        return [
            {"class_name": "Tomato___Late_blight", "class_key": "tomato_late_blight", "confidence": 93.4},
            {"class_name": "Tomato___Early_blight", "class_key": "tomato_early_blight", "confidence": 4.1},
            {"class_name": "Potato___Late_blight", "class_key": "potato_late_blight", "confidence": 1.2},
        ][:top_k]


def png_bytes(size=(64, 64)):
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 140, 60)).save(buf, "PNG")
    buf.seek(0)
    return buf


class AppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = create_app({
            "TESTING": True,
            "DATABASE": str(Path(self.tmp.name) / "test.db"),
            "UPLOAD_FOLDER": str(Path(self.tmp.name) / "uploads"),
        })
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def token(self, path="/login"):
        html = self.client.get(path).get_data(as_text=True)
        return re.search(r'name="csrf_token" value="([^"]+)"', html).group(1)

    def register(self, name="farmer1"):
        return self.client.post("/register", data={
            "csrf_token": self.token("/register"), "username": name,
            "email": f"{name}@example.com", "password": "password123", "confirm": "password123",
        }, follow_redirects=True)

    def upload(self, data, filename="leaf.png", predictor=None):
        payload = {"csrf_token": self.token("/detect"), "image": (data, filename)}
        with mock.patch("app.routes.get_predictor", return_value=predictor or FakePredictor()):
            return self.client.post("/detect", data=payload, content_type="multipart/form-data")

    def test_public_pages(self):
        for path in ("/", "/about", "/login", "/register"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_login_required(self):
        for path in ("/detect", "/dashboard", "/history"):
            self.assertEqual(self.client.get(path).status_code, 302, path)

    def test_csrf_blocks_post_without_token(self):
        self.assertEqual(self.client.post("/login", data={"identity": "a", "password": "b"}).status_code, 400)

    def test_full_flow(self):
        self.assertEqual(self.register().status_code, 200)

        # upload -> prediction saved -> redirected to result page
        resp = self.upload(png_bytes())
        self.assertEqual(resp.status_code, 302)
        result = self.client.get(resp.headers["Location"])
        html = result.get_data(as_text=True)
        self.assertEqual(result.status_code, 200)
        self.assertIn("Late blight", html)
        self.assertIn("93.4%", html)
        self.assertIn("Infected plant", html)

        # dashboard and history show it
        dash = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn("Total predictions", dash)
        self.assertIn("Late blight", dash)
        self.assertIn("Late blight", self.client.get("/history").get_data(as_text=True))

        # PDF report
        pid = int(re.search(r"/result/(\d+)", resp.headers["Location"]).group(1))
        pdf = self.client.get(f"/report/{pid}")
        self.assertEqual(pdf.status_code, 200)
        self.assertTrue(pdf.data.startswith(b"%PDF"))

        # image is served to its owner
        files = list(Path(self.app.config["UPLOAD_FOLDER"]).iterdir())
        self.assertEqual(len(files), 1)
        img = self.client.get(f"/image/{files[0].name}")
        self.assertEqual(img.status_code, 200)
        img.close()

        # delete removes row and file
        self.client.post(f"/delete/{pid}", data={"csrf_token": self.token("/history")})
        self.assertEqual(self.client.get(f"/result/{pid}").status_code, 404)
        self.assertEqual(list(Path(self.app.config["UPLOAD_FOLDER"]).iterdir()), [])

    def test_rejects_bad_uploads(self):
        self.register()
        self.assertEqual(self.upload(io.BytesIO(b"hello"), "notes.txt").status_code, 302)
        self.assertEqual(self.upload(io.BytesIO(b"not really a png"), "fake.png").status_code, 302)
        self.assertEqual(list(Path(self.app.config["UPLOAD_FOLDER"]).iterdir()), [])
        self.assertIn("valid JPG or PNG", self.client.get("/detect").get_data(as_text=True))

    def test_missing_model_message(self):
        self.register()
        from ml.predictor import ModelNotFoundError
        bad = mock.Mock()
        bad.predict.side_effect = ModelNotFoundError("The trained model was not found. Train it first.")
        self.upload(png_bytes(), predictor=bad)
        self.assertIn("trained model was not found", self.client.get("/detect").get_data(as_text=True))

    def test_users_cannot_see_each_others_results(self):
        self.register("alice")
        pid = int(re.search(r"/result/(\d+)", self.upload(png_bytes()).headers["Location"]).group(1))
        self.client.post("/logout", data={"csrf_token": self.token("/detect")})
        self.register("bob")
        self.assertEqual(self.client.get(f"/result/{pid}").status_code, 404)
        self.assertEqual(self.client.get(f"/report/{pid}").status_code, 404)

    def test_all_27_classes_have_info(self):
        with self.app.app_context():
            from app.database import get_db
            self.assertEqual(get_db().execute("SELECT COUNT(*) FROM diseases").fetchone()[0], 27)


if __name__ == "__main__":
    unittest.main()
