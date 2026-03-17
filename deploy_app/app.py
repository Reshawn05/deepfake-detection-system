import os
import numpy as np
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import cv2

# ====== CONFIG ======
MODEL_PATH = r"A:\College\Domain Knowledge project\Project\deploy_app\models\fine_tuned_xception_hard_fakes.h5"
IMG_SIZE = (224, 224)
CASCADE_PATH = r"A:\College\Domain Knowledge project\Project\deploy_app\haarcascades\haarcascade_frontalface_default.xml"

# ====== LOAD MODEL & FACE DETECTOR ======
model = tf.keras.models.load_model(MODEL_PATH)
class_indices = {'fake': 0, 'real': 1}
index_to_class = {v: k for k, v in class_indices.items()}

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

app = Flask(__name__)

# ====== IMAGE PREPROCESSING + FACE CHECK ======
def preprocess_and_check_face(file_storage):
    tmp_path = "temp_upload_image.jpg"
    file_storage.save(tmp_path)

    img_cv = cv2.imread(tmp_path)
    if img_cv is None:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None, False

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=6,
        minSize=(60, 60)
    )
    print("Faces detected:", len(faces))

    if len(faces) == 0:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None, False

    img = load_img(tmp_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    try:
        os.remove(tmp_path)
    except OSError:
        pass

    return img_array, True


# ====== ROUTES ======

# Web page with upload form
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# Simple health check
@app.route("/ping", methods=["GET"])
def ping():
    return jsonify({"status": "ok"})

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    img, has_face = preprocess_and_check_face(file)

    if not has_face:
        return jsonify({
            "error": "No face detected. This model only works on face images similar to the training data."
        }), 200

    preds = model.predict(img)
    class_index = int(np.argmax(preds, axis=1)[0])
    class_name = index_to_class[class_index]
    confidence = float(np.max(preds))

    return jsonify({"prediction": class_name, "confidence": confidence})

print("Registered routes:", app.url_map)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
