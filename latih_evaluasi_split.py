# -*- coding: utf-8 -*-
"""
latih_evaluasi_split.py — Latih + evaluasi LENGKAP untuk projek-semester5.

SUMBER DATA — default-nya langsung dataset_latih (folder per-kelas yang
sudah dibersihkan dari duplikat):

    dataset_latih/ada_resi/*.jpg        (255 foto unik)
    dataset_latih/bukan_resi/*.jpg      (200 foto unik)
    dataset_latih/tidak_ada_resi/*.jpg  (272 foto unik)

Dalam mode default ini script membagi sendiri secara SEIMBANG di dalam
program (bukan membagi folder fisik): duplikat disaring dulu (grup nama
putaran/copy + hash byte-identik — logika sama dengan
buat_split_seimbang.py), lalu dari foto unik tiap kelas diambil
160 train + 40 test (seed 42, kelas diproses urut abjad, satu RNG
bersama — sama persis dengan keluaran script split). Daftar pembagiannya
ditulis ke split_manifest.csv supaya bisa diperiksa ulang.
Mode folder tetap tersedia: --train <folder> --test <folder> membaca
folder split yang sudah jadi dan tidak membagi lagi.

ISI (satu kali jalan, tiga bagian):
  1. TRAINING model utama: StandardScaler + SVM RBF C=5.
     -> akurasi latih, akurasi uji, CV 5-fold di data train,
        classification report, CONFUSION MATRIX, model .pkl.
  2. PERBANDINGAN 8 ALGORITMA pada train/test yang sama persis
     (parameter sama dengan banding_grup_foto_asli.py):
     SVM RBF, Random Forest, Deep Learning (MLP), Logistic Regression,
     SVM Linear, GaussianNB, Decision Tree, kNN.
     -> tabel latih / uji / CV5, diurutkan dari akurasi uji tertinggi.
  3. EPOCH: kurva belajar per epoch 1..50.
     JUJUR SOAL METODE: SVC RBF asli TIDAK punya epoch (ia menyelesaikan
     latihannya sekali tuntas). Kurva epoch di sini milik model
     PENDAMPING yang meniru kernel RBF: fitur distandardisasi ->
     aproksimasi Nystroem (300 komponen, gamma 'scale' dihitung dari
     fitur SETELAH scaler, sama seperti pipeline SVC) -> SGDClassifier
     loss hinge dilatih per epoch (partial_fit, urutan diacak tiap
     epoch, seed 42). Model resmi yang disimpan & dipakai sistem tetap
     SVM RBF C=5 dari bagian 1.

FITUR (identik latih_dari_folder.py & model yang sudah berjalan):
  foto -> RGB; grayscale -> CLAHE (2.0, 8x8) -> Bilateral (9, 75, 75)
  -> resize 64x64 -> HOG (9 orientasi, sel 8x8, blok 2x2) = 1.764 angka;
  histogram RGB foto asli 3 kanal x 16 bin = 48 angka; total 1.812.

Cara pakai (di folder projek-semester5):
  python3.14 latih_evaluasi_split.py                      # dari dataset_latih
  python3.14 latih_evaluasi_split.py --epochs 50 --out model_svm_resi.pkl
  python3.14 latih_evaluasi_split.py --tanpa-cv           # lebih cepat
  python3.14 latih_evaluasi_split.py --train dataset_split_seimbang/train \
                                     --test dataset_split_seimbang/test

Keluaran:
  model_svm_resi.pkl          model utama {"model": pipeline, "kelas": [...]}
  hasil_evaluasi_split.txt    laporan lengkap 3 bagian
  perbandingan_algoritma.csv  tabel perbandingan (latih, uji, cv5)
  confusion_matrix_svm.png    gambar confusion matrix model utama
  confusion_matrix_semua_algoritma.txt   confusion matrix 8 algoritma (teks)
  confusion_matrix_semua_algoritma.png   gambar gabungan 8 confusion matrix
  hasil_epoch_svm.txt         tabel epoch 1..N
  kurva_epoch_svm.png         grafik akurasi latih/uji per epoch
  split_manifest.csv          (mode --data) daftar file train/test hasil bagi
"""
import argparse
import csv
import hashlib
import os
import random
import re
import sys

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    import cv2
except ImportError:
    cv2 = None

EKSTENSI = (".jpg", ".jpeg", ".png")
SEED = 42


# ---------------------------------------------------------------- fitur
def prapemrosesan(abu):
    """Grayscale -> CLAHE -> Bilateral (sama persis latih_dari_folder.py)."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) belum terpasang: pip install opencv-python")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    tajam = clahe.apply(abu)
    return cv2.bilateralFilter(tajam, d=9, sigmaColor=75, sigmaSpace=75)


def fitur_gambar(path):
    """Preprocessing -> HOG + histogram warna -> vektor 1.812 angka."""
    img = Image.open(path).convert("RGB")
    abu = np.asarray(img.convert("L"))
    olah = prapemrosesan(abu)
    kecil = np.asarray(Image.fromarray(olah).resize((64, 64)), dtype=float) / 255.0
    fitur_hog = hog(kecil, orientations=9, pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2), visualize=False)
    arr = np.asarray(img.resize((64, 64)), dtype=float) / 255.0
    hist = np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 1))[0]
                           for c in range(3)]).astype(float)
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([fitur_hog, hist])


# ------------------------------------------------- dedup (dari script split)
def nama_grup(nama_file):
    """Kunci foto asli: buang suffix _r90/_r180/_r270 dan ' copy' berulang."""
    dasar = os.path.splitext(nama_file)[0]
    while True:
        m = re.search(r"_r(90|180|270)$", dasar, flags=re.IGNORECASE)
        if m:
            dasar = dasar[: m.start()]
            continue
        m = re.search(r"\s+copy(\s*\(\d+\))?$", dasar, flags=re.IGNORECASE)
        if m:
            dasar = dasar[: m.start()]
            continue
        break
    return dasar.strip().lower()


def skor_representatif(nama_file):
    penalti = 0
    if re.search(r"_r(90|180|270)", nama_file, flags=re.IGNORECASE):
        penalti += 2
    if re.search(r"\s+copy", nama_file, flags=re.IGNORECASE):
        penalti += 1
    return (penalti, len(nama_file), nama_file.lower())


def hash_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def kumpulkan_unik(folder_kelas):
    """1 wakil per foto asli: grup nama dulu, lalu hash byte-identik."""
    semua = sorted(f for f in os.listdir(folder_kelas)
                   if f.lower().endswith(EKSTENSI))
    per_grup = {}
    for nama in semua:
        per_grup.setdefault(nama_grup(nama), []).append(nama)
    unik, hash_terlihat = [], {}
    for grup in sorted(per_grup):
        wakil = sorted(per_grup[grup], key=skor_representatif)[0]
        path = os.path.join(folder_kelas, wakil)
        h = hash_file(path)
        if h in hash_terlihat:
            continue
        hash_terlihat[h] = grup
        unik.append({"nama": wakil, "path": path, "grup": grup})
    return unik, len(semua)


def muat_dan_bagi(akar, n_train_minta, n_test, seed):
    """Mode --data: dedup per kelas lalu bagi seimbang di dalam program.

    Logika bagi sama persis dengan buat_split_seimbang.py mode balanced:
    grup diurutkan, satu RNG bersama, kelas diproses urut abjad,
    train = min(target, unik_terkecil - test) per kelas.
    Fitur diekstrak SEKALI per foto unik, lalu vektornya dibagi.
    """
    if not os.path.isdir(akar):
        sys.exit(f"Folder data tidak ketemu: {akar}")
    kelas_list = sorted(d for d in os.listdir(akar)
                        if os.path.isdir(os.path.join(akar, d)))
    data_unik = {}
    for k in kelas_list:
        unik, n_file = kumpulkan_unik(os.path.join(akar, k))
        data_unik[k] = unik
        print(f"  {k}: {n_file} file -> {len(unik)} foto unik")
    kelas_list = [k for k in kelas_list if data_unik[k]]
    if len(kelas_list) < 2:
        sys.exit("Butuh minimal 2 kelas berisi foto.")
    terkecil = min(len(data_unik[k]) for k in kelas_list)
    train_per = min(n_train_minta, terkecil - n_test)
    if train_per <= 0:
        sys.exit("Kelas terkecil tidak cukup untuk test sebanyak itu.")
    if train_per < n_train_minta:
        print(f"PERHATIAN: train disesuaikan {n_train_minta} -> {train_per}/kelas "
              f"(kelas terkecil cuma {terkecil} foto unik).")
    rng = random.Random(seed)
    X_tr, y_tr, X_te, y_te = [], [], [], []
    manifest = []
    grup_tr, grup_te = set(), set()
    for k in kelas_list:
        unik = sorted(data_unik[k], key=lambda d: d["grup"])
        rng.shuffle(unik)
        for split, daftar, tujuan_x, tujuan_y, kg in (
                ("train", unik[:train_per], X_tr, y_tr, grup_tr),
                ("test", unik[train_per:train_per + n_test], X_te, y_te, grup_te)):
            for item in daftar:
                tujuan_x.append(fitur_gambar(item["path"]))
                tujuan_y.append(k)
                manifest.append({"file": item["nama"], "kelas": k,
                                   "split": split, "grup": f"{k}/{item['grup']}"})
                kg.add(f"{k}/{item['grup']}")
        print(f"  {k}: train {min(train_per, len(unik))} | test "
              f"{len(unik[train_per:train_per + n_test])} | "
              f"cadangan {len(unik) - train_per - n_test}")
    irisan = grup_tr & grup_te
    assert not irisan, f"KEBOCORAN: grup menyeberang train/test: {irisan}"
    print(f"Verifikasi anti-bocor: irisan grup train/test = 0 -> OK")
    with open("split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "kelas", "split", "grup"])
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda m: (m["kelas"], m["split"], m["file"])))
    print("Daftar pembagian ditulis ke split_manifest.csv")
    return (np.array(X_tr), np.array(y_tr), np.array(X_te), np.array(y_te),
            kelas_list)


def muat_folder(akar, label):
    """Mode folder: baca folder split yang sudah jadi (train/test)."""
    if not os.path.isdir(akar):
        sys.exit(f"Folder {label} tidak ketemu: {akar}")
    X, y = [], []
    for k in sorted(d for d in os.listdir(akar)
                    if os.path.isdir(os.path.join(akar, d))):
        folder = os.path.join(akar, k)
        for nama in sorted(os.listdir(folder)):
            if nama.lower().endswith(EKSTENSI):
                X.append(fitur_gambar(os.path.join(folder, nama)))
                y.append(k)
    print(f"{label}: {len(X)} foto dari {akar}")
    return np.array(X), np.array(y)


def simpan_confusion_png(cm, kelas, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib belum terpasang — gambar confusion matrix dilewati)")
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(kelas)), kelas, rotation=20, ha="left")
    ax.set_yticks(range(len(kelas)), kelas)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title("Confusion Matrix — SVM RBF C=5 (data test)")
    maks = cm.max() if cm.size else 0
    for i in range(len(kelas)):
        for j in range(len(kelas)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > maks / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- model
def buat_model():
    """8 algoritma, parameter sama persis dengan banding_grup_foto_asli.py."""
    return {
        "SVM RBF C=5": make_pipeline(
            StandardScaler(), SVC(C=5, kernel="rbf", random_state=SEED)),
        "SVM Linear C=1": make_pipeline(
            StandardScaler(), SVC(C=1, kernel="linear", random_state=SEED)),
        "Decision Tree d=4": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "Random Forest 200": RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1),
        "kNN k=5": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "GaussianNB": GaussianNB(),
        "Deep Learning (MLP)": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300,
                          random_state=SEED)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_latih",
                    help="folder data per-kelas untuk mode bagi-di-program "
                         "(default: dataset_latih)")
    ap.add_argument("--train", default=None,
                    help="folder train per-kelas (mode folder; wajib bareng --test)")
    ap.add_argument("--test", default=None,
                    help="folder test per-kelas (mode folder; wajib bareng --train)")
    ap.add_argument("--split-train", type=int, default=160,
                    help="mode --data: target train per kelas (default 160)")
    ap.add_argument("--split-test", type=int, default=40,
                    help="mode --data: test per kelas (default 40)")
    ap.add_argument("--out", default="model_svm_resi.pkl",
                    help="file model utama keluaran")
    ap.add_argument("--epochs", type=int, default=50,
                    help="jumlah epoch untuk kurva model pendamping (default 50)")
    ap.add_argument("--komponen", type=int, default=300,
                    help="jumlah fitur aproksimasi Nystroem (default 300)")
    ap.add_argument("--tanpa-cv", action="store_true",
                    help="lewati cross-validation 5-fold (lebih cepat)")
    args = ap.parse_args()

    print("Memuat + ekstrak fitur (1.812 angka per foto) ...")
    if args.train or args.test:
        if not (args.train and args.test):
            sys.exit("--train dan --test harus diberikan bersamaan.")
        X_tr, y_tr = muat_folder(args.train, "train")
        X_te, y_te = muat_folder(args.test, "test")
        kelas = sorted(set(y_tr.tolist()))
        if sorted(set(y_te.tolist())) != kelas:
            sys.exit(f"Kelas train {kelas} != kelas test "
                     f"{sorted(set(y_te.tolist()))} — periksa folder split-nya.")
        sumber = f"folder train={args.train} test={args.test}"
    else:
        print(f"Mode dataset_latih: bagi seimbang di dalam program "
              f"(target train {args.split_train}/kelas, test {args.split_test}/kelas)")
        X_tr, y_tr, X_te, y_te, kelas = muat_dan_bagi(
            args.data, args.split_train, args.split_test, SEED)
        sumber = (f"{args.data} dibagi internal seimbang "
                  f"{args.split_train}/{args.split_test} per kelas, seed {SEED}")
    if len(kelas) < 2:
        sys.exit("Butuh minimal 2 kelas untuk melatih classifier.")
    for k in kelas:
        print(f"  {k}: train {(y_tr == k).sum()} | test {(y_te == k).sum()}")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    laporan = [f"Evaluasi dari: {sumber}",
               f"Kelas: {kelas} | fitur: {X_tr.shape[1]} angka/foto"]

    # ================= BAGIAN 1: training model utama =================
    print("\n" + "=" * 68)
    print("BAGIAN 1 — TRAINING MODEL UTAMA: SVM RBF C=5")
    print("=" * 68)
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=5, probability=True,
                              random_state=SEED))
    model.fit(X_tr, y_tr)
    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)
    acc_tr = accuracy_score(y_tr, pred_tr)
    acc_te = accuracy_score(y_te, pred_te)
    cv_svm = None
    if not args.tanpa_cv:
        cv_svm = cross_val_score(model, X_tr, y_tr, cv=cv).mean()
    cm = confusion_matrix(y_te, pred_te, labels=kelas)
    print(f"Akurasi latih : {acc_tr:.3f}")
    print(f"Akurasi uji   : {acc_te:.3f}")
    if cv_svm is not None:
        print(f"CV 5-fold (di data train): {cv_svm:.3f}")
    print("\nClassification report (test):")
    print(classification_report(y_te, pred_te, digits=3))
    print(f"Confusion matrix (test) — baris = sebenarnya, kolom = prediksi {kelas}:")
    print(cm)
    joblib.dump({"model": model, "kelas": kelas}, args.out)
    simpan_confusion_png(cm, kelas, "confusion_matrix_svm.png")
    print(f"\nModel disimpan: {args.out}")
    laporan += ["", "BAGIAN 1 — SVM RBF C=5 (model utama)",
                f"akurasi latih {acc_tr:.3f} | akurasi uji {acc_te:.3f}"
                + (f" | CV5-train {cv_svm:.3f}" if cv_svm is not None else ""),
                "classification report (test):",
                classification_report(y_te, pred_te, digits=3),
                f"confusion matrix (baris=sebenarnya, kolom=prediksi) {kelas}:",
                str(cm)]

    # ================= BAGIAN 2: perbandingan algoritma =================
    print("\n" + "=" * 68)
    print("BAGIAN 2 — PERBANDINGAN 8 ALGORITMA (train/test yang sama)")
    print("=" * 68)
    hasil = []
    cm_semua = {}
    for nama, m in buat_model().items():
        m.fit(X_tr, y_tr)
        a_tr = accuracy_score(y_tr, m.predict(X_tr))
        pred_te_m = m.predict(X_te)
        a_te = accuracy_score(y_te, pred_te_m)
        a_cv = None if args.tanpa_cv else cross_val_score(m, X_tr, y_tr, cv=cv).mean()
        cm_semua[nama] = confusion_matrix(y_te, pred_te_m, labels=kelas)
        hasil.append((nama, a_tr, a_te, a_cv))
        print(f"{nama:22s} latih {a_tr:.3f} | uji {a_te:.3f}"
              + (f" | CV5 {a_cv:.3f}" if a_cv is not None else ""))
    hasil.sort(key=lambda r: r[2], reverse=True)
    print("\nPeringkat (akurasi uji tertinggi -> terendah):")
    for i, (nama, a_tr, a_te, a_cv) in enumerate(hasil, 1):
        print(f"{i}. {nama:22s} uji {a_te:.3f} | latih {a_tr:.3f}"
              + (f" | CV5 {a_cv:.3f}" if a_cv is not None else ""))
    with open("perbandingan_algoritma.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["algoritma", "akurasi_latih", "akurasi_uji", "cv5_train"])
        for nama, a_tr, a_te, a_cv in hasil:
            w.writerow([nama, f"{a_tr:.3f}", f"{a_te:.3f}",
                        "" if a_cv is None else f"{a_cv:.3f}"])
    # Confusion matrix SEMUA algoritma (di data test yang sama persis).
    with open("confusion_matrix_semua_algoritma.txt", "w", encoding="utf-8") as f:
        f.write("Confusion matrix SEMUA algoritma (data test yang sama)\n")
        f.write(f"Baris = sebenarnya, kolom = prediksi {kelas}\n\n")
        for nama, _a_tr, _a_te, _a_cv in hasil:
            f.write(f"{nama}\n{cm_semua[nama]}\n\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 4, figsize=(14, 7))
        for ax, (nama, _a_tr, a_te, _a_cv) in zip(axes.flat, hasil):
            cm_m = cm_semua[nama]
            ax.imshow(cm_m, cmap="Blues")
            ax.set_title(f"{nama}\nuji {a_te:.3f}", fontsize=10)
            ax.set_xticks(range(len(kelas)), kelas, rotation=20, ha="left", fontsize=8)
            ax.set_yticks(range(len(kelas)), kelas, fontsize=8)
            maks = cm_m.max() if cm_m.size else 0
            for i in range(len(kelas)):
                for j in range(len(kelas)):
                    ax.text(j, i, str(cm_m[i, j]), ha="center", va="center",
                            fontsize=9,
                            color="white" if cm_m[i, j] > maks / 2 else "black")
        fig.suptitle("Confusion Matrix — semua algoritma (data test)")
        fig.tight_layout()
        fig.savefig("confusion_matrix_semua_algoritma.png", dpi=150)
        plt.close(fig)
        print("Gambar gabungan: confusion_matrix_semua_algoritma.png")
    except ImportError:
        print("(matplotlib belum terpasang — gambar gabungan dilewati)")
    print("Teks: confusion_matrix_semua_algoritma.txt")
    laporan += ["", "BAGIAN 2 — Perbandingan algoritma (urut akurasi uji):"]
    for i, (nama, a_tr, a_te, a_cv) in enumerate(hasil, 1):
        laporan.append(f"{i}. {nama}: latih {a_tr:.3f} | uji {a_te:.3f}"
                       + (f" | CV5 {a_cv:.3f}" if a_cv is not None else ""))

    # ================= BAGIAN 3: epoch (model pendamping) =================
    print("\n" + "=" * 68)
    print("BAGIAN 3 — KURVA EPOCH (model pendamping Nystroem + SGD, BUKAN SVC)")
    print("=" * 68)
    scaler = StandardScaler().fit(X_tr)
    Zl0 = scaler.transform(X_tr)
    Zu0 = scaler.transform(X_te)
    # gamma 'scale' dari fitur SETELAH distandardisasi — sama seperti yang
    # diterima SVC di dalam pipeline (pipeline menjalankan scaler lebih dulu).
    gamma = 1.0 / (X_tr.shape[1] * Zl0.var())
    komponen = min(args.komponen, len(y_tr))
    nys = Nystroem(kernel="rbf", gamma=gamma, n_components=komponen,
                   random_state=SEED)
    Zl = nys.fit_transform(Zl0)
    Zu = nys.transform(Zu0)
    print(f"gamma = {gamma:.6f} | Nystroem {komponen} komponen | "
          f"epoch 1..{args.epochs}")
    sgd = SGDClassifier(loss="hinge", random_state=SEED)
    rng = np.random.default_rng(SEED)
    baris = []
    for epoch in range(1, args.epochs + 1):
        urutan = rng.permutation(len(y_tr))
        sgd.partial_fit(Zl[urutan], y_tr[urutan], classes=np.array(kelas))
        a_l = accuracy_score(y_tr, sgd.predict(Zl))
        a_u = accuracy_score(y_te, sgd.predict(Zu))
        baris.append((epoch, a_l, a_u))
        print(f"epoch {epoch:3d} | akurasi latih {a_l:.3f} | akurasi uji {a_u:.3f}")
    terbaik = max(baris, key=lambda b: b[2])
    print(f"\nAkurasi uji terbaik {terbaik[2]:.3f} pada epoch ke-{terbaik[0]}")
    print("(SVC RBF resmi tidak punya epoch — kurva ini milik model "
          "pendamping aproksimasi kernel, untuk menunjukkan proses belajar "
          "per putaran; model yang disimpan tetap SVM RBF C=5 bagian 1.)")
    with open("hasil_epoch_svm.txt", "w", encoding="utf-8") as f:
        f.write("Kurva epoch model PENDAMPING (Nystroem RBF + SGD hinge), "
                "bukan SVC.\n")
        f.write(f"gamma={gamma:.6f} komponen={komponen} seed={SEED}\n")
        f.write("epoch | akurasi_latih | akurasi_uji\n")
        for e, a_l, a_u in baris:
            f.write(f"{e} | {a_l:.3f} | {a_u:.3f}\n")
        f.write(f"terbaik: epoch {terbaik[0]} akurasi uji {terbaik[2]:.3f}\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.2))
        ax.plot([b[0] for b in baris], [b[1] for b in baris], label="latih")
        ax.plot([b[0] for b in baris], [b[2] for b in baris], label="uji")
        ax.set_xlabel("epoch")
        ax.set_ylabel("akurasi")
        ax.set_title("Kurva epoch — model pendamping Nystroem + SGD (aproksimasi RBF)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig("kurva_epoch_svm.png", dpi=150)
        plt.close(fig)
    except ImportError:
        print("(matplotlib belum terpasang — gambar kurva epoch dilewati)")
    laporan += ["", "BAGIAN 3 — Epoch model pendamping (Nystroem + SGD)",
                f"terbaik: epoch {terbaik[0]} akurasi uji {terbaik[2]:.3f}; "
                f"epoch terakhir {baris[-1][0]}: latih {baris[-1][1]:.3f} "
                f"uji {baris[-1][2]:.3f}",
                "(tabel lengkap di hasil_epoch_svm.txt)"]

    with open("hasil_evaluasi_split.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(laporan) + "\n")
    print("\nSELESAI. Berkas: hasil_evaluasi_split.txt, "
          "perbandingan_algoritma.csv, hasil_epoch_svm.txt, "
          "confusion_matrix_svm.png, kurva_epoch_svm.png, " + args.out)


if __name__ == "__main__":
    main()
