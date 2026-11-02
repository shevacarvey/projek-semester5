

import os
import re
import time

import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import cv2

BASE = os.path.dirname(os.path.abspath(__file__))
EKSTENSI = (".jpg", ".jpeg", ".png")


def nama_grup(nama_file, kelas):
    """Kunci kelompok foto asli dari nama file.

    Buang ekstensi, lalu buang berulang suffix putaran (_r90/_r180/
    _r270) dan suffix " copy" sampai bersih.
    """
    dasar = os.path.splitext(nama_file)[0]
    while True:
        m = re.search(r"_r(90|180|270)$", dasar, flags=re.IGNORECASE)
        if m:
            dasar = dasar[:m.start()]
            continue
        m = re.search(r"\s+copy$", dasar, flags=re.IGNORECASE)
        if m:
            dasar = dasar[:m.start()]
            continue
        break
    return f"{kelas}/{dasar.strip().lower()}"


def buat_model():
    return {
        "SVM RBF C=5": make_pipeline(StandardScaler(), SVC(C=5, kernel="rbf", random_state=42)),
        "SVM Linear C=1": make_pipeline(StandardScaler(), SVC(C=1, kernel="linear", random_state=42)),
        "Decision Tree d=4": DecisionTreeClassifier(max_depth=4, random_state=42),
        "Random Forest 200": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "kNN k=5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
        "GaussianNB": GaussianNB(),
        "Deep Learning (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)),
    }


def fitur_gambar(path):
    img = Image.open(path).convert("RGB")
    abu = np.asarray(img.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    olah = cv2.bilateralFilter(clahe.apply(abu), d=9, sigmaColor=75, sigmaSpace=75)
    kecil = np.asarray(Image.fromarray(olah).resize((64, 64)), dtype=float) / 255.0
    f_hog = hog(kecil, orientations=9, pixels_per_cell=(8, 8),
                cells_per_block=(2, 2), visualize=False)
    arr = np.asarray(img.resize((64, 64)), dtype=float) / 255.0
    hist = np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 1))[0]
                           for c in range(3)]).astype(float)
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([f_hog, hist])


def main():
    akar = os.path.join(BASE, "dataset_latih")
    paths, y, grup = [], [], []
    for k in sorted(os.listdir(akar)):
        folder = os.path.join(akar, k)
        if not os.path.isdir(folder):
            continue
        for nama in sorted(os.listdir(folder)):
            if nama.lower().endswith(EKSTENSI):
                paths.append(os.path.join(folder, nama))
                y.append(k)
                grup.append(nama_grup(nama, k))
    y = np.array(y)
    grup = np.array(grup)
    kelas = sorted(set(y.tolist()))
    print(f"Total file foto : {len(y)}")
    print(f"Total foto ASLI : {len(set(grup.tolist()))} kelompok "
          f"(sisanya salinan putaran/duplikat dari foto yang sama)")
    for k in kelas:
        print(f"  {k}: {(y == k).sum()} file dari "
              f"{len(set(grup[y == k].tolist()))} foto asli")

    print("\nMenghitung fitur 1.812 untuk semua foto ...")
    X = np.array([fitur_gambar(p) for p in paths])

    # ---------- Split utama: per kelompok foto asli ----------
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    idx_tr, idx_te = next(sgkf.split(X, y, grup))
    tumpang = set(grup[idx_tr]) & set(grup[idx_te])
    assert not tumpang, f"Grup bocor ke dua sisi: {tumpang}"
    print(f"\n{'='*70}")
    print("SPLIT PER KELOMPOK FOTO ASLI (angka yang dilaporkan)")
    print(f"Latih {len(idx_tr)} file | Uji {len(idx_te)} file | "
          f"kelompok uji tidak pernah muncul di latih (terverifikasi)")
    hasil = {}
    for nama, model in buat_model().items():
        t0 = time.time()
        model.fit(X[idx_tr], y[idx_tr])
        y_pred = model.predict(X[idx_te])
        latih = accuracy_score(y[idx_tr], model.predict(X[idx_tr]))
        uji = accuracy_score(y[idx_te], y_pred)
        skor_cv = cross_val_score(
            buat_model()[nama], X, y, groups=grup, cv=sgkf).mean()
        cm = confusion_matrix(y[idx_te], y_pred, labels=kelas)
        rep = classification_report(y[idx_te], y_pred, labels=kelas,
                                    output_dict=True, zero_division=0)
        hasil[nama] = (latih, uji, skor_cv)
        print(f"\n{nama}: latih={latih:.3f} uji={uji:.3f} CV5-grup={skor_cv:.3f} "
              f"({time.time()-t0:.1f} dtk)")
        print(f"  Confusion uji (baris=sebenarnya, kolom=prediksi, urutan {kelas}):")
        print(f"  {cm.tolist()}")
        for k in kelas:
            print(f"  {k}: precision={rep[k]['precision']:.3f} "
                  f"recall={rep[k]['recall']:.3f} f1={rep[k]['f1-score']:.3f} "
                  f"(n={int(rep[k]['support'])})")

    # ---------- Pembanding: split lama per file (bocor) ----------
    print(f"\n{'='*70}")
    print("PEMBANDING — SVM RBF dengan SPLIT LAMA per file (BOCOR, jangan dilaporkan)")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    m = buat_model()["SVM RBF C=5"]
    m.fit(X_tr, y_tr)
    uji_lama = accuracy_score(y_te, m.predict(X_te))
    cv_lama = cross_val_score(
        buat_model()["SVM RBF C=5"], X, y,
        cv=StratifiedKFold(5, shuffle=True, random_state=42)).mean()
    print(f"SVM RBF split per file : uji={uji_lama:.3f} CV5={cv_lama:.3f}")
    print(f"SVM RBF split per grup : uji={hasil['SVM RBF C=5'][1]:.3f} "
          f"CV5-grup={hasil['SVM RBF C=5'][2]:.3f}")
    print("Selisihnya = besar kebocoran dari putaran foto yang sama.")

    banding_cnn(paths, y, kelas, idx_tr, idx_te)


def banding_cnn(paths, y, kelas, idx_tr, idx_te):
    """CNN MobileNetV2 di foto mentah, split kelompok yang sama persis.
    Hanya jalan bila TensorFlow terpasang; selain itu dilewati."""
    print(f"\n{'='*70}\nCNN — MobileNetV2 transfer learning (foto mentah)")
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
        from tensorflow.keras.applications import MobileNetV2
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    except Exception:
        print("Dilewati: TensorFlow tidak terpasang di mesin ini.")
        return
    peta = {k: i for i, k in enumerate(kelas)}
    y_idx = np.array([peta[v] for v in y])

    def muat(i):
        im = Image.open(paths[i]).convert("RGB").resize((128, 128))
        return preprocess_input(np.asarray(im, dtype=np.float32))

    X_img = np.array([muat(i) for i in range(len(y))])
    base = MobileNetV2(weights="imagenet", include_top=False,
                       pooling="avg", input_shape=(128, 128, 3))
    base.trainable = False
    F = base.predict(X_img, batch_size=32, verbose=0)
    model = models.Sequential([
        layers.Input(shape=(F.shape[1],)),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(len(kelas), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(F[idx_tr], y_idx[idx_tr], epochs=20, batch_size=32, verbose=0)
    uji = model.evaluate(F[idx_te], y_idx[idx_te], verbose=0)[1]
    print(f"CNN MobileNetV2: uji={uji:.3f} (split kelompok yang sama, epochs=20, tanpa CV)")


if __name__ == "__main__":
    main()
