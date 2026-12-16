



# LeafScan: Crop Disease Detection using Machine Learning

A web application that detects plant diseases from a photo of a leaf. Upload an image, and the app predicts the disease with an **EfficientNetB4** deep learning model, shows a confidence score, and explains the symptoms, causes, treatment and prevention. Every prediction is saved to a SQLite database and shown on a personal dashboard.

> LeafScan gives an automated estimate from a single photo. It does not replace professional agricultural advice.

## Features

- Upload a JPG/JPEG/PNG leaf image (max 8 MB) with live preview and drag-and-drop
- Predicted disease, healthy/infected status and confidence percentage (ring chart plus top-3 bar chart)
- Symptoms, causes, treatment and prevention for 27 classes (Tomato, Potato, Pepper, Apple, Grape, Corn, including healthy leaves)
- User registration and login (hashed passwords, CSRF protection)
- Dashboard: total, healthy and infected counts, average confidence, most frequent problems
- Prediction history with per-item delete and "delete all"
- Downloadable PDF report for every prediction
- Responsive green and white design for desktop and mobile

## Technology stack

| Layer | Tools |
|---|---|
| Frontend | HTML5, CSS3, vanilla JavaScript (custom CSS, no framework needed) |
| Backend | Python 3.10, Flask, Flask-Login |
| Machine learning | TensorFlow / Keras, EfficientNetB4, NumPy, Pandas, Matplotlib, Seaborn, Scikit-learn |
| Database | SQLite |
| Reports | ReportLab |

## Project structure

```
crop-disease-detection/
├── app/                      Flask application
│   ├── __init__.py           app factory, config, CSRF, error pages
│   ├── routes.py             pages: detect, result, dashboard, history, delete, report
│   ├── auth.py               register / login / logout
│   ├── database.py           SQLite connection and table definitions
│   ├── disease_info.py       loads and looks up the disease knowledge base
│   ├── report.py             PDF report generation
│   ├── templates/            HTML pages (Jinja2)
│   └── static/css, js        styling and front-end behaviour
│   └── static/uploads/       uploaded leaf images (git-ignored)
├── ml/                       machine learning code
│   ├── config.py             shared paths and settings
│   ├── prepare_data.py       select classes, sample, split train/val/test
│   ├── train.py              EfficientNetB4 transfer learning
│   ├── evaluate.py           test accuracy, classification report, confusion matrix
│   └── predictor.py          loads the model and predicts one image
├── data/
│   ├── raw/                  downloaded PlantVillage (git-ignored)
│   ├── processed/            train / val / test splits (git-ignored)
│   └── disease_info.json     symptoms, causes, treatment, prevention
├── models/                   trained model + class_names.json (git-ignored)
├── database/                 app.db (git-ignored)
├── reports/                  training curves, confusion matrix, metrics
├── tests/smoke_test.py       end-to-end test of the web app
├── check_setup.py            verifies the environment
├── run.py                    starts the web app
├── requirements.txt
└── README.md
```

## Installation (macOS, Apple Silicon M1)

```bash
brew install python@3.10 git
git clone <your-repo-url> crop-disease-detection && cd crop-disease-detection
python3.10 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python check_setup.py
```

`tensorflow-metal` lets TensorFlow use the Apple GPU. If you hit GPU errors, remove it or train with `--cpu`.

## Dataset

[PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) (color images, 38 classes, about 800 MB). This project uses the 27 classes for Apple, Corn, Grape, Pepper, Potato and Tomato.

```bash
pip install kaggle
mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/raw --unzip
```

Or download it in the browser and unzip it into `data/raw/`. Check with `ls data/raw`.

**Important limitation:** PlantVillage images are photographed on plain backgrounds. Test-set accuracy will look high, but accuracy on real field photos is usually lower.

## Model training

Run all commands from the project root with the virtual environment active.

**1. Sample workflow (fast, proves the pipeline works):**
```bash
python -m ml.prepare_data --mode sample --per-class 100
python -m ml.train --epochs-head 5 --epochs-finetune 5
python -m ml.evaluate
```

**2. Full dataset (much longer; hours on a laptop):**
```bash
python -m ml.prepare_data --mode full
python -m ml.train --epochs-head 5 --epochs-finetune 10 --batch-size 16
python -m ml.evaluate
```

Training works in two phases: (1) train a new classification head on top of the frozen ImageNet-pretrained EfficientNetB4, (2) fine-tune its top layers with a small learning rate. Images are resized to 380 × 380 and augmented (flips, rotation, zoom, contrast). Data is split 70% / 15% / 15% into train / validation / test.

Outputs:

- `models/crop_model.keras` and `models/class_names.json`
- `reports/training_curves.png`, `reports/history.csv`
- `reports/classification_report.txt`, `reports/confusion_matrix.png`, `reports/metrics.json`

### Results

Fill this in with **your own** numbers from `reports/metrics.json` after training. Do not copy figures from elsewhere.

| Run | Training accuracy | Validation accuracy | Test accuracy |
|---|---|---|---|
| Sample (100 images/class) | | | |
| Full dataset | | | |

If problems appear: out-of-memory → `--batch-size 8`; Metal/GPU errors → `--cpu`.

## Run the web app

```bash
source venv/bin/activate
python run.py
```

Open <http://127.0.0.1:5001>, create an account, and upload a leaf image. (Port 5001 is used because macOS reserves 5000 for AirPlay.)

The app needs `models/crop_model.keras` to make predictions. Without it, the detect page shows a message telling you to train the model.

## Tests

```bash
python -m unittest tests.smoke_test -v
```

The smoke test covers registration, login, upload validation, prediction storage, dashboard, PDF report, delete, and access control. It uses a stand-in for the model, so it checks the web app, not model accuracy.

## Screenshots

Add your screenshots to a `docs/screenshots/` folder and link them here:

```markdown
![Home](docs/screenshots/home.png)
![Detection](docs/screenshots/detect.png)
![Result](docs/screenshots/result.png)
![Dashboard](docs/screenshots/dashboard.png)
```

## Sharing the model and dataset (GitHub size limits)

GitHub rejects files over 100 MB, and the trained model and dataset are larger than that. They are git-ignored. Options:

- **GitHub Releases:** attach `crop_model.keras` (up to 2 GB per file) to a release.
- **Hugging Face Hub:** free hosting for model files.
- **Git LFS:** version large files (free quota is limited).
- **Google Drive:** share a download link and note it here.

Document the download link and where to place the file (`models/`) in this README.

## Security notes

- Uploads are limited to JPG/JPEG/PNG, 8 MB, verified with Pillow, and saved under random filenames.
- Passwords are hashed; all forms use CSRF tokens; users can only see their own images and results.
- Before deploying publicly, set a `SECRET_KEY` environment variable, use HTTPS, and run behind a production server (for example gunicorn), not `python run.py`.

## License

Choose a license (for example MIT) and add a `LICENSE` file. PlantVillage has its own license terms; check them before redistributing the data.

## Project demo
https://youtu.be/EqgCkVfYP_4
