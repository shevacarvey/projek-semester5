# -*- coding: utf-8 -*-
"""
buat_split_seimbang.py — Bikin split train/test SEIMBANG dari dataset_latih
projek-semester5, duplikat dibuang dulu.

Masalah di dataset sekarang (audit LIVE dari repo GitHub, 11 Nov 2026,
HEAD 114f6f0 — dihitung dari nama file + blob SHA repo):
  ada_resi       : 360 file dari 255 foto asli  (105 duplikat: 81 putaran/
                   copy + 24 byte-identik beda nama, mis. (140).jpg = (191).jpg)
  bukan_resi     : 200 file dari 199 foto asli  (1 duplikat byte-identik
                   beda nama: 37.jpg = 50.jpg)
  tidak_ada_resi : 360 file dari 272 foto asli  (88 duplikat: 87 putaran
                   + 1 byte-identik: 55.jpg = 85.jpg)
  Total 920 file, tapi foto aslinya cuma 726. Sisanya salinan putaran
  (_r90/_r180/_r270), " copy", dan copy byte-identik beda nama dari foto
  yang sama.

Kenapa train TIDAK BISA dipaksa 200 unik per kelas:
  bukan_resi cuma punya 199 foto asli. Kalau 200 itu semua masuk train,
  test untuk bukan_resi jadi 0 — kelas itu tidak bisa dievaluasi sama
  sekali. Target yang dipilih pengguna: 160 train / 40 test per kelas
  (rasio 80:20). Karena itu mode default script ini "balanced":
    train_per_kelas = min(permintaan_train, unik_terkecil - test_per_kelas)
  Dengan angka dataset sekarang: min(160, 199-40) = 159.
  Hasil: train 159/kelas (477), test 40/kelas (120) — dua-duanya seimbang,
  selisih 1 dari target murni karena stok unik bukan_resi memang 199.

Kalau tetap mau memaksa train 200 persis, pakai --mode strict
(train = 200/kelas dari foto unik, test = sisa unik: ada 76, tidak 73,
bukan 0). Script akan memperingatkan keras soal test bukan_resi = 0.

ATURAN ANTI-BOCOR:
  - 1 foto asli = 1 file di seluruh output. Semua salinan putaran/copy
    dan copy byte-identik (hash sama) dibuang, yang disimpan hanya file
    aslinya (nama tanpa suffix putaran/copy diutamakan).
  - Split dilakukan per foto asli unik, jadi tidak ada grup yang
    menyeberang train <-> test. Script memverifikasi ini sendiri dan
    berhenti kalau irisan grup tidak kosong.
  - Folder SUMBER tidak diubah dan tidak dihapus. Hasil bersih ditulis
    ke folder keluaran baru. "Menghapus duplikat" = duplikat tidak ikut
    ke dataset hasil, bukan menghapus file asli di dataset_latih.

Cara pakai (di folder projek-semester5, sejajar dataset_latih):
  python3 buat_split_seimbang.py
  python3 buat_split_seimbang.py --data dataset_latih --out dataset_split_seimbang
  python3 buat_split_seimbang.py --mode strict        # paksa train 200 persis
  python3 buat_split_seimbang.py --test 50             # test 50/kelas -> train jadi 150/kelas

Keluaran:
  dataset_split_seimbang/train/<kelas>/*.jpg
  dataset_split_seimbang/test/<kelas>/*.jpg
  dataset_split_seimbang/split_manifest.csv   (file, kelas, split, grup)
  dataset_split_seimbang/RINGKASAN_SPLIT.txt
"""
import argparse
import csv
import hashlib
import os
import random
import re
import shutil
import sys

EKSTENSI = (".jpg", ".jpeg", ".png")


def nama_grup(nama_file):
    """Kunci foto asli: buang suffix _r90/_r180/_r270 dan ' copy' berulang.
    Sama persis dengan logika banding_grup_foto_asli.py yang sudah teruji."""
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
    """File asli (tanpa suffix putaran/copy) didahulukan sebagai wakil grup."""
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
    """Kembalikan (daftar_unik, statistik) — 1 wakil per foto asli.

    daftar_unik: list dict {nama, path, grup}
    Duplikat dibuang dalam 2 lapis:
      1. grup nama (putaran/copy dari foto asli yang sama)
      2. hash byte-identik (copy persis walau namanya beda total)
    """
    semua = sorted(f for f in os.listdir(folder_kelas)
                   if f.lower().endswith(EKSTENSI))
    per_grup = {}
    for nama in semua:
        per_grup.setdefault(nama_grup(nama), []).append(nama)

    unik = []
    hash_terlihat = {}
    duplikat_hash = 0
    for grup in sorted(per_grup):
        wakil = sorted(per_grup[grup], key=skor_representatif)[0]
        path = os.path.join(folder_kelas, wakil)
        h = hash_file(path)
        if h in hash_terlihat:
            duplikat_hash += 1
            continue  # byte-identik dengan grup lain -> duplikat juga
        hash_terlihat[h] = grup
        unik.append({"nama": wakil, "path": path, "grup": grup})
    stat = {
        "file": len(semua),
        "grup_nama": len(per_grup),
        "unik": len(unik),
        "duplikat": len(semua) - len(unik),
        "duplikat_hash": duplikat_hash,
    }
    return unik, stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_latih",
                    help="folder sumber per-kelas (default: dataset_latih)")
    ap.add_argument("--out", default="dataset_split_seimbang",
                    help="folder keluaran (default: dataset_split_seimbang)")
    ap.add_argument("--train", type=int, default=160,
                    help="target file train per kelas (default: 160 — keputusan "
                         "11 Nov 2026: rasio 80:20, target 160 train / 40 test "
                         "per kelas; mode balanced menyesuaikan ke stok unik "
                         "kelas terkecil, di data sekarang jadi 159/40)")
    ap.add_argument("--test", type=int, default=40,
                    help="file test per kelas di mode balanced (default: 40)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["balanced", "strict"], default="balanced",
                    help="balanced: train+test sama-sama seimbang. "
                         "strict: train dipaksa persis --train, test = sisa.")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"Folder sumber tidak ketemu: {args.data} "
                 f"(jalankan dari folder projek-semester5)")

    kelas_list = sorted(d for d in os.listdir(args.data)
                        if os.path.isdir(os.path.join(args.data, d)))
    if len(kelas_list) < 2:
        sys.exit(f"Butuh minimal 2 folder kelas di {args.data}, ketemu: {kelas_list}")

    # ---- Audit + dedup -------------------------------------------------
    print("=" * 68)
    print("AUDIT DATASET (sebelum split)")
    print("=" * 68)
    data_unik = {}
    for kelas in kelas_list:
        unik, stat = kumpulkan_unik(os.path.join(args.data, kelas))
        data_unik[kelas] = unik
        print(f"{kelas:16s}: {stat['file']:4d} file -> {stat['unik']:4d} foto asli unik "
              f"(duplikat dibuang: {stat['duplikat']}, "
              f"di antaranya byte-identik: {stat['duplikat_hash']})")
    total_file = sum(len(os.listdir(os.path.join(args.data, k))) for k in kelas_list)
    total_unik = sum(len(v) for v in data_unik.values())
    print(f"{'TOTAL':16s}: {total_file:4d} file -> {total_unik:4d} foto asli unik")
    unik_terkecil = min(len(v) for v in data_unik.values())
    kelas_terkecil = min(data_unik, key=lambda k: len(data_unik[k]))
    print(f"Kelas paling sedikit foto uniknya: {kelas_terkecil} ({unik_terkecil})")

    # ---- Tentukan ukuran split ----------------------------------------
    if args.mode == "balanced":
        train_per = min(args.train, unik_terkecil - args.test)
        test_per = args.test
        if train_per <= 0:
            sys.exit("Kelas terkecil tidak cukup untuk test sebanyak itu. "
                     "Kurangi --test.")
        if train_per < args.train:
            print("\nPERHATIAN: train disesuaikan dari "
                  f"{args.train} -> {train_per} per kelas.")
            print(f"Alasan: {kelas_terkecil} cuma punya {unik_terkecil} foto unik. "
                  f"Train {args.train} akan menyisakan test "
                  f"{unik_terkecil - args.train} untuk kelas itu, jadi train+test "
                  "tidak bisa sama-sama seimbang.")
    else:  # strict
        train_per = args.train
        test_per = None  # sisa unik per kelas
        print(f"\nMODE STRICT: train dipaksa {train_per}/kelas, test = sisa unik.")
        for kelas in kelas_list:
            sisa = len(data_unik[kelas]) - train_per
            if sisa <= 0:
                print(f"PERINGATAN KERAS: test {kelas} = {max(sisa, 0)} — kelas ini "
                      "TIDAK bisa dievaluasi di test.")

    # ---- Acak deterministik + split + salin ----------------------------
    if os.path.exists(args.out):
        sys.exit(f"Folder keluaran sudah ada: {args.out} "
                 "(hapus/rename dulu supaya tidak tercampur)")
    rng = random.Random(args.seed)
    manifest = []
    grup_train, grup_test = set(), set()
    ringkasan = []
    for kelas in kelas_list:
        unik = sorted(data_unik[kelas], key=lambda d: d["grup"])
        rng.shuffle(unik)
        if args.mode == "balanced":
            latih = unik[:train_per]
            uji = unik[train_per:train_per + test_per]
            sisa = unik[train_per + test_per:]
        else:
            latih = unik[:train_per]
            uji = unik[train_per:]
            sisa = []
        for split, daftar, kumpul_grup in (("train", latih, grup_train),
                                           ("test", uji, grup_test)):
            tujuan = os.path.join(args.out, split, kelas)
            os.makedirs(tujuan, exist_ok=True)
            for item in daftar:
                shutil.copy2(item["path"], os.path.join(tujuan, item["nama"]))
                manifest.append({"file": item["nama"], "kelas": kelas,
                                   "split": split, "grup": f"{kelas}/{item['grup']}"})
                kumpul_grup.add(f"{kelas}/{item['grup']}")
        ringkasan.append((kelas, len(data_unik[kelas]), len(latih), len(uji), len(sisa)))
        print(f"{kelas:16s}: unik {len(data_unik[kelas]):4d} -> "
              f"train {len(latih):4d}, test {len(uji):4d}, tidak dipakai {len(sisa):4d}")

    # ---- Verifikasi anti-bocor -----------------------------------------
    irisan = grup_train & grup_test
    assert not irisan, f"KEBOCORAN: grup menyeberang train/test: {irisan}"
    n_train = sum(1 for m in manifest if m["split"] == "train")
    n_test = sum(1 for m in manifest if m["split"] == "test")
    print("=" * 68)
    print(f"VERIFIKASI: irisan grup train/test = {len(irisan)} (harus 0) -> OK")
    print(f"TOTAL KELUARAN: train {n_train} + test {n_test} = {n_train + n_test} "
          "file, semuanya foto asli unik, tanpa duplikat.")
    print("=" * 68)

    with open(os.path.join(args.out, "split_manifest.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "kelas", "split", "grup"])
        w.writeheader()
        w.writerows(sorted(manifest, key=lambda m: (m["kelas"], m["split"], m["file"])))
    with open(os.path.join(args.out, "RINGKASAN_SPLIT.txt"), "w", encoding="utf-8") as f:
        f.write(f"Split seimbang dari {args.data} (mode={args.mode}, seed={args.seed})\n")
        f.write("kelas | foto_unik | train | test | tidak_dipakai\n")
        for kelas, unik_n, tr, te, sisa in ringkasan:
            f.write(f"{kelas} | {unik_n} | {tr} | {te} | {sisa}\n")
        f.write(f"TOTAL train {n_train}, test {n_test}, irisan grup train/test 0.\n")
        f.write("Duplikat (putaran _r90/_r180/_r270, ' copy', byte-identik) "
                "tidak ikut ke keluaran.\n")
    print(f"Tersimpan di: {args.out}/ (train/, test/, split_manifest.csv, "
          "RINGKASAN_SPLIT.txt)")


if __name__ == "__main__":
    main()
