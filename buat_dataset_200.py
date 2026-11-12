# -*- coding: utf-8 -*-
"""
buat_dataset_200.py — Buat dataset SEIMBANG persis N foto unik per kelas.

Kondisi dataset_latih sekarang (11 Nov 2026, semua unik):
ada_resi 255, bukan_resi 200, tidak_ada_resi 272. Script ini menyalin
200 foto per kelas ke folder BARU (default dataset_seimbang_200/):

  ada_resi        255 -> 200 dipakai, 55 cadangan
  bukan_resi      200 -> 200 dipakai, 0 cadangan
  tidak_ada_resi  272 -> 200 dipakai, 72 cadangan

Aturan mainnya:
  - dataset_latih TIDAK diubah sama sekali; script hanya MENYALIN keluar.
  - Duplikat disaring dulu (grup nama putaran/copy + hash byte-identik,
    logika sama dengan script split), jadi yang dihitung foto unik.
  - Pilihan foto per kelas diacak DETERMINISTIK (seed 42, urutan grup
    terurut lalu satu RNG bersama, kelas alfabetis) — dijalankan ulang
    di mana pun hasilnya sama persis.
  - Foto yang tidak terpilih TIDAK dibuang: namanya tercatat sebagai
    'cadangan' di dataset_seimbang_200_manifest.csv, tetap utuh di
    dataset_latih, dan bisa dipakai kapan pun (mis. menambal kelas SPX).
  - Folder tujuan yang sudah ada ditolak (tidak menimpa diam-diam).

Sesudah folder jadi, latih + evaluasi seperti biasa dari folder itu:
    python3.14 latih_evaluasi_split.py --data dataset_seimbang_200
Karena tiap kelas pas 200, split internal 160/40 memakai SELURUH foto
di folder itu — tidak ada sisa, dan tetap apple-to-apple.

Cara pakai (di folder projek-semester5):
  python3.14 buat_dataset_200.py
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
    """Daftar (nama_grup, path_wakil) satu per foto asli unik."""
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
        unik.append((grup, path))
    return unik, len(semua)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset_latih")
    ap.add_argument("--out", default="dataset_seimbang_200")
    ap.add_argument("--per", type=int, default=200,
                    help="jumlah foto unik per kelas")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"Folder data tidak ketemu: {args.data}")
    if os.path.exists(args.out):
        sys.exit(f"Folder {args.out} SUDAH ADA — hapus/pindah dulu "
                 f"kalau mau buat ulang, script tidak menimpa.")

    kelas_list = sorted(d for d in os.listdir(args.data)
                        if os.path.isdir(os.path.join(args.data, d)))
    rng = random.Random(args.seed)
    baris, ringkas = [], []
    rencana = {}
    for k in kelas_list:
        unik, n_file = kumpulkan_unik(os.path.join(args.data, k))
        if len(unik) < args.per:
            sys.exit(f"Kelas {k} cuma punya {len(unik)} foto unik, "
                     f"kurang dari target {args.per} — berhenti, "
                     f"tidak ada yang dibuat.")
        grups = sorted(g for g, _ in unik)
        rng.shuffle(grups)
        path_by_grup = dict(unik)
        dipilih = grups[: args.per]
        cadangan = grups[args.per:]
        rencana[k] = (path_by_grup, dipilih, cadangan)
        ringkas.append((k, n_file, len(unik), len(dipilih), len(cadangan)))
        for g in dipilih:
            baris.append([k, os.path.basename(path_by_grup[g]), "dipakai"])
        for g in cadangan:
            baris.append([k, os.path.basename(path_by_grup[g]), "cadangan"])

    for k, (path_by_grup, dipilih, _c) in rencana.items():
        os.makedirs(os.path.join(args.out, k))
        for g in dipilih:
            shutil.copy2(path_by_grup[g],
                         os.path.join(args.out, k,
                                      os.path.basename(path_by_grup[g])))

    manifest = args.out + "_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kelas", "file", "peran"])
        w.writerows(baris)

    print(f"Dataset seimbang dibuat: {args.out}/ (seed {args.seed})")
    for k, n_file, n_unik, n_pakai, n_cad in ringkas:
        print(f"  {k}: {n_file} file -> {n_unik} unik -> "
              f"{n_pakai} dipakai, {n_cad} cadangan")
    total = sum(r[3] for r in ringkas)
    print(f"TOTAL dipakai: {total} foto "
          f"({args.per} x {len(ringkas)} kelas)")
    print(f"Manifest (termasuk daftar cadangan): {manifest}")
    print("dataset_latih tidak diubah sama sekali.")
    print("Langkah berikutnya:")
    print(f"  python3.14 latih_evaluasi_split.py --data {args.out}")


if __name__ == "__main__":
    main()
