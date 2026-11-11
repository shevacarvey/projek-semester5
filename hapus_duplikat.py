# -*- coding: utf-8 -*-
"""
hapus_duplikat.py — Rapikan dataset_latih: pindahkan/hapus 194 file duplikat
sesuai daftar_duplikat.csv (hasil audit live repo GitHub, 11 Nov 2026).

Duplikat = salinan putaran (_r90/_r180/_r270), file " copy", dan copy
byte-identik beda nama (mis. dataset_resi (191).jpg isinya persis sama
dengan (140).jpg). File ASLI yang dipertahankan tidak ada di daftar ini.

ANGKA: dataset_latih 920 file -> 726 foto unik
  ada_resi 360 -> 255 (105 duplikat) | bukan_resi 200 -> 199 (1)
  tidak_ada_resi 360 -> 272 (88)

AMAN secara default:
  - Tanpa argumen: DRY RUN, cuma menampilkan yang AKAN dipindah.
  - --jalan     : pindahkan duplikat ke folder _karantina_duplikat/<kelas>/
                  (bisa dikembalikan kapan saja, tinggal pindah balik).
  - --jalan --hapus : hapus permanen (tidak bisa dikembalikan kecuali
                  dari git — file-file ini memang sudah ter-commit di repo,
                  jadi tetap bisa diambil lagi dari riwayat git).

Cara pakai (di folder projek-semester5, sejajar dataset_latih):
  python3 hapus_duplikat.py            # cek dulu (dry run)
  python3 hapus_duplikat.py --jalan    # pindahkan ke karantina
Sesudah itu, kalau mau repo ikut bersih:
  git add -A
  git commit -m "Buang 194 file duplikat dataset_latih (sisa 726 foto unik)"
  git push
"""
import argparse
import csv
import os
import shutil
import sys

DAFTAR = "daftar_duplikat.csv"
SUMBER = "dataset_latih"
KARANTINA = "_karantina_duplikat"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jalan", action="store_true",
                    help="benar-benar jalankan (default: dry run saja)")
    ap.add_argument("--hapus", action="store_true",
                    help="dengan --jalan: hapus permanen, bukan karantina")
    args = ap.parse_args()

    if not os.path.isfile(DAFTAR):
        sys.exit(f"{DAFTAR} tidak ketemu — jalankan dari folder projek-semester5.")
    if not os.path.isdir(SUMBER):
        sys.exit(f"Folder {SUMBER} tidak ketemu.")

    with open(DAFTAR, encoding="utf-8") as f:
        baris = list(csv.DictReader(f))
    print(f"Daftar duplikat: {len(baris)} file")

    ketemu, hilang = 0, []
    for b in baris:
        asal = os.path.join(SUMBER, b["kelas"], b["file"])
        if not os.path.isfile(asal):
            hilang.append(asal)
            continue
        ketemu += 1
        if not args.jalan:
            continue
        if args.hapus:
            os.remove(asal)
        else:
            tujuan = os.path.join(KARANTINA, b["kelas"], b["file"])
            os.makedirs(os.path.dirname(tujuan), exist_ok=True)
            shutil.move(asal, tujuan)

    print(f"Ketemu di disk: {ketemu} | tidak ketemu: {len(hilang)}")
    for h in hilang[:10]:
        print(f"  TIDAK ADA: {h}")
    if not args.jalan:
        print("DRY RUN — belum ada yang dipindah/dihapus. "
              "Jalankan dengan --jalan untuk eksekusi (mode karantina).")
    elif args.hapus:
        print(f"SELESAI: {ketemu} file duplikat DIHAPUS permanen dari {SUMBER}/.")
    else:
        print(f"SELESAI: {ketemu} file duplikat dipindah ke {KARANTINA}/ "
              f"(isi {SUMBER}/ sekarang tinggal foto unik).")


if __name__ == "__main__":
    main()
