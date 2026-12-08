"""Small Flask interface for the trained CIFAR-10 CNN."""

from pathlib import Path
import numpy as np
from PIL import Image
from flask import Flask, render_template, request
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "cnn_model.keras"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # 5 MB
model = None

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Model not found. Please run train.py first.")
        model = tf.keras.models.load_model(MODEL_PATH)
    return model

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None
    image_url = None

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if not uploaded_file or uploaded_file.filename == "":
            error = "Please choose an image first."
        elif not allowed_file(uploaded_file.filename):
            error = "Please upload a PNG, JPG, JPEG, BMP or WEBP image."
        else:
            try:
                image = Image.open(uploaded_file.stream).convert("RGB")
                image = image.resize((32, 32))
                image_array = np.asarray(image, dtype=np.float32)
                probabilities = get_model().predict(np.expand_dims(image_array, axis=0), verbose=0)[0]
                best_index = int(np.argmax(probabilities))
                prediction = CLASS_NAMES[best_index]
                confidence = float(probabilities[best_index]) * 100

                # Save a preview with a safe generated filename.
                preview_path = UPLOAD_DIR / "latest_upload.png"
                image.save(preview_path)
                image_url = "/uploaded-image"
            except FileNotFoundError as exc:
                error = str(exc)
            except Exception:
                error = "The image could not be processed. Please try another image."

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error=error,
        image_url=image_url,
    )

@app.route("/uploaded-image")
def uploaded_image():
    from flask import send_file
    preview_path = UPLOAD_DIR / "latest_upload.png"
    if not preview_path.exists():
        return ("No image uploaded", 404)
    return send_file(preview_path, mimetype="image/png")

if __name__ == "__main__":
    app.run(debug=True)
