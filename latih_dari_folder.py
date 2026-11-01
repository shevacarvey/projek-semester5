"""
Latih klasifikasi gambar dari FOLDER + PREPROCESSING (metode baru).

Struktur dataset yang dibaca (nama subfolder = label kelas):
    <folder_data>/ada_resi/*.jpg
    <folder_data>/tidak_ada_resi/*.jpg
    (nama kelas bebas — apa pun nama subfoldernya jadi labelnya)

Alur tiap foto (preprocessing dulu, baru fitur, baru latih):
  1. Buka foto -> RGB.
  2. PREPROCESSING (metode baru, sama seperti notebook & v2):
     grayscale -> CLAHE (clipLimit 2.0, tile 8x8) -> Bilateral Filter
     (d=9, sigmaColor=75, sigmaSpace=75). CLAHE meratakan pencahayaan
     tidak merata, bilateral menghaluskan tekstur kardus/plastik
     tanpa mengaburkan tepi teks.
  3. FITUR: HOG dari citra hasil preprocessing (resize 64x64) +
     histogram warna RGB (3 kanal x 16 bin) -> 1.812 angka.
     (Tahap threshold/morfologi/Canny TIDAK dipakai untuk fitur
     classifier — tahap itu untuk deteksi label & OCR, bukan untuk
     melatih classifier.)
  4. MODEL: StandardScaler + SVM RBF (C=5), split latih/uji 80/20
     (stratified, random_state=42).

Syarat: minimal 2 kelas (2 subfolder). Bila hanya 1 kelas yang
ditemukan, script MENOLAK melatih dan menjelaskan alasannya —
classifier tidak bisa belajar dari satu kelas saja.

Jalankan:
  python latih_dari_folder.py --data <folder_data>
  python latih_dari_folder.py --data dataset_latih --out model_folder.pkl
Keluaran: model .pkl + hasil_latih_folder.txt + ringkasan di terminal.
"""
import argparse
import os
import sys

import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

try:
    import cv2
except ImportError:
    cv2 = None

EKSTENSI = (".jpg", ".jpeg", ".png")


def prapemrosesan(abu):
    """Grayscale -> CLAHE -> Bilateral (metode baru). Butuh OpenCV."""
    if cv2 is None:
        raise RuntimeError("OpenCV (cv2) belum terpasang: pip install opencv-python")
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    tajam = clahe.apply(abu)
    return cv2.bilateralFilter(tajam, d=9, sigmaColor=75, sigmaSpace=75)


def fitur_gambar(path):
    """Preprocessing -> HOG + histogram warna -> vektor 1.812 angka."""
    img = Image.open(path).convert("RGB")
    abu = np.asarray(img.convert("L"))  # grayscale penuh
    olah = prapemrosesan(abu)
    kecil = np.asarray(Image.fromarray(olah).resize((64, 64)), dtype=float) / 255.0
    fitur_hog = hog(kecil, orientations=9, pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2), visualize=False)
    arr = np.asarray(img.resize((64, 64)), dtype=float) / 255.0
    hist = np.concatenate([np.histogram(arr[:, :, c], bins=16, range=(0, 1))[0]
                           for c in range(3)]).astype(float)
    hist = hist / (hist.sum() + 1e-9)
    return np.concatenate([fitur_hog, hist])


def muat_dataset(akar):
    """Jalanin semua subfolder di akar: nama subfolder = label."""
    kelas = sorted(d for d in os.listdir(akar)
                   if os.path.isdir(os.path.join(akar, d)))
    X, y = [], []
    for k in kelas:
        folder = os.path.join(akar, k)
        for nama in sorted(os.listdir(folder)):
            if nama.lower().endswith(EKSTENSI):
                X.append(fitur_gambar(os.path.join(folder, nama)))
                y.append(k)
    return np.array(X), np.array(y), kelas


def main():
    ap = argparse.ArgumentParser(description="Latih dari folder + preprocessing.")
    ap.add_argument("--data", required=True, help="Folder data (subfolder = kelas)")
    ap.add_argument("--out", default="model_folder.pkl", help="File model keluaran")
    ap.add_argument("--test-size", type=float, default=0.2)
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        print(f"Folder tidak ditemukan: {args.data}")
        print("Struktur yang diharapkan:")
        print(f"  {args.data}/ada_resi/*.jpg")
        print(f"  {args.data}/tidak_ada_resi/*.jpg")
        sys.exit(2)

    X, y, kelas = muat_dataset(args.data)
    # Kelas yang dihitung = kelas yang BENAR-BENAR ada fotonya
    # (folder kosong tidak dihitung — bug ini ketemu saat demo:
    # folder tidak_ada_resi sempat kosong tapi tetap terhitung kelas).
    kelas_isi = sorted(set(y.tolist())) if len(y) else []
    print(f"Total: {len(X)} gambar | Kelas berisi foto: {kelas_isi}")
    if len(kelas_isi) < 2:
        print()
        print("TIDAK BISA MELATIH: hanya "
              f"{len(kelas_isi)} kelas yang berisi foto "
              f"({kelas_isi[0] if kelas_isi else 'tidak ada foto'}).")
        print("Classifier butuh minimal 2 kelas untuk belajar pembeda.")
        print("Tambahkan satu folder lagi, misal:")
        print(f"  {args.data}/tidak_ada_resi/*.jpg   (foto paket tanpa label)")
        print("lalu jalankan lagi script ini tanpa mengubah apa pun.")
        sys.exit(3)
    kelas = kelas_isi
    for k in kelas:
        print(f"  {k}: {(y == k).sum()} foto")

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y)
    model = make_pipeline(StandardScaler(),
                          SVC(kernel="rbf", C=5, probability=True, random_state=42))
    model.fit(X_latih, y_latih)
    pred = model.predict(X_uji)
    print(f"\nDimensi fitur: {X.shape[1]} (HOG hasil preprocessing + histogram warna)")
    print(f"Akurasi latih: {accuracy_score(y_latih, model.predict(X_latih)):.3f}")
    print(f"Akurasi uji  : {accuracy_score(y_uji, pred):.3f}")
    print("\nClassification report (uji):")
    print(classification_report(y_uji, pred, digits=3))
    print(f"Confusion matrix (uji) — baris = sebenarnya, kolom = prediksi {kelas}:")
    print(confusion_matrix(y_uji, pred, labels=kelas))

    joblib.dump({"model": model, "kelas": kelas}, args.out)
    with open("hasil_latih_folder.txt", "w") as f:
        f.write(f"Dataset: {args.data} ({len(X)} gambar, kelas {kelas})\n")
        f.write(f"Fitur: HOG preprocessing + histogram warna ({X.shape[1]} angka)\n")
        f.write(f"Akurasi latih: {accuracy_score(y_latih, model.predict(X_latih)):.3f}\n")
        f.write(f"Akurasi uji: {accuracy_score(y_uji, pred):.3f}\n")
        f.write(f"Confusion matrix:\n{confusion_matrix(y_uji, pred, labels=kelas)}\n")
    print(f"\nModel disimpan: {args.out} | Laporan: hasil_latih_folder.txt")


if __name__ == "__main__":
    main()
