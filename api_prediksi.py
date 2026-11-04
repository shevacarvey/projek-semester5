import base64
import io
import os
import time

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from skimage.feature import hog

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model_svm_resi.pkl")

_data = joblib.load(MODEL_PATH)
MODEL = _data["model"] if isinstance(_data, dict) else _data
KELAS = _data["kelas"] if isinstance(_data, dict) and "kelas" in _data \
    else list(MODEL.classes_)

app = Flask(__name__)


def fitur_dari_gambar(img_rgb):
    """PIL RGB -> vektor 1.812 angka. Identik latih_dari_folder.py."""
    abu = np.asarray(img_rgb.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    olah = cv2.bilateralFilter(clahe.apply(abu), d=9, sigmaColor=75, sigmaSpace=75)
    kecil = np.asarray(Image.fromarray(olah).resize((64, 64)), dtype=float) / 255.0
    f_hog = hog(kecil, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), visualize=False)
    arr = np.asarray(img_rgb.resize((64, 64)), dtype=float) / 255.0
    hist = np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 1))[0]
                           for c in range(3)]).astype(float)
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([f_hog, hist])


@app.get("/")
def info():
    return jsonify({
        "nama": "API Sistem Cerdas Loker Paket Pintar",
        "model": "SVM RBF (C=5) — model_svm_resi.pkl",
        "kelas": KELAS,
        "endpoint": {
            "GET /health": "cek kesiapan server & model",
            "POST /predict": "upload gambar (form field 'file') atau "
                             "JSON {'gambar_base64': '...'}",
        },
    })


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": os.path.basename(MODEL_PATH),
                    "kelas": KELAS, "jumlah_fitur": 1812})


@app.post("/predict")
def predict():
    t0 = time.time()
    img = None
    if "file" in request.files and request.files["file"].filename:
        img = Image.open(request.files["file"].stream).convert("RGB")
    elif request.is_json and request.json and "gambar_base64" in request.json:
        mentah = base64.b64decode(request.json["gambar_base64"])
        img = Image.open(io.BytesIO(mentah)).convert("RGB")
    if img is None:
        return jsonify({"error": "kirim gambar lewat form field 'file' "
                                 "atau JSON 'gambar_base64'"}), 400
    try:
        X = fitur_dari_gambar(img).reshape(1, -1)
        label = str(MODEL.predict(X)[0])
        proba = {}
        if hasattr(MODEL, "predict_proba"):
            for k, p in zip(KELAS, MODEL.predict_proba(X)[0]):
                proba[str(k)] = round(float(p), 4)
        return jsonify({
            "prediksi": label,
            "kepercayaan": proba.get(label),
            "probabilitas": proba,
            "jumlah_fitur": int(X.shape[1]),
            "waktu_proses_detik": round(time.time() - t0, 3),
        })
    except Exception as e:  # gambar rusak / bukan gambar
        return jsonify({"error": f"gagal memproses gambar: {e}"}), 422


if __name__ == "__main__":
    
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
