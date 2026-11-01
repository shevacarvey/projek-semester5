"""
API Endpoint Model Sistem Cerdas — Loker Paket Pintar
=====================================================
Mengintegrasikan model utama SVM (model_svm_resi.pkl, format dict
{"model": pipeline, "kelas": [...]}) ke endpoint HTTP yang bisa
diuji dengan request & response.

Jalankan:
    pip install flask
    python api_prediksi.py
    -> server di http://127.0.0.1:5000

Endpoint:
    GET  /         Info API + daftar endpoint (JSON)
    GET  /health   Cek server & model siap (JSON)
    POST /predict  Upload gambar -> prediksi ada_resi / tidak_ada_resi

Contoh uji dengan curl (request -> response):
    curl http://127.0.0.1:5000/health

    curl -X POST -F "file=@contoh.jpg" http://127.0.0.1:5000/predict
    -> {"prediksi": "ada_resi",
        "kepercayaan": 0.93,
        "probabilitas": {"ada_resi": 0.93, "tidak_ada_resi": 0.07},
        "jumlah_fitur": 1812,
        "waktu_proses_detik": 0.21}

    # Boleh juga JSON base64:
    curl -X POST -H "Content-Type: application/json" \\
         -d '{"gambar_base64": "<isi base64>"}' \\
         http://127.0.0.1:5000/predict

PENTING: preprocessing + fitur di file ini IDENTIK dengan yang
dipakai melatih (latih_dari_folder.py): RGB -> grayscale -> CLAHE
(2.0, 8x8) -> Bilateral (9/75/75) -> resize 64x64 -> HOG (1.764)
+ histogram RGB (48) = 1.812 angka. Kalau urutan ini beda, prediksi
API akan beda dari hasil evaluasi, jadi JANGAN diubah sendiri-sendiri.
"""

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
    # Di Mac, port 5000 sering dipakai AirPlay Receiver. Kalau bentrok:
    #   PORT=5001 python api_prediksi.py   lalu pakai port 5001 di curl.
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
