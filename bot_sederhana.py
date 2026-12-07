"""
bot_sederhana.py - Bot auto-klik Warung Life Simulator (versi tutorial)

Yang dikerjakan bot:
  1. Membaca kertas PESANAN pembeli (contoh: "Es krim 0/1")
  2. Mengklik barang yang diminta sampai jumlahnya terpenuhi
  3. Menjawab dialog "Minta ngutang" dan menolak ajakan mini-game ("Nanti saja")

Cara pakai:
  pip install -r requirements.txt
  python bot_sederhana.py            # jalan beneran
  python bot_sederhana.py --uji      # hanya membaca & menampilkan, TIDAK mengklik

Cara berhenti: tekan Ctrl+C di terminal,
atau gerakkan mouse ke pojok KIRI-ATAS layar (pengaman pyautogui).
"""
import ctypes
import difflib
import re
import sys
import time

import cv2
import mss
import numpy as np
import pyautogui
import pygetwindow as gw
from rapidocr_onnxruntime import RapidOCR

# ======================= PENGATURAN (boleh diubah) =======================
JUDUL_JENDELA = "Warung"   # potongan judul jendela game
TERIMA_UTANG = True        # True = "Kasih utang", False = "Tolak"
JEDA_KLIK = 0.05           # detik antar klik
UJI_COBA = "--uji" in sys.argv

# Nama barang di warung (dipakai untuk membetulkan salah baca OCR)
BARANG = [
    "Mie goreng", "Mie rebus", "Telur", "Kopi sachet", "Beras", "Buku tulis",
    "Makanan kucing", "Sayuran", "Obat", "Galon", "LPG 3 kg", "Gula",
    "Teh celup", "Minyak goreng", "Sabun mandi", "Deterjen",
    "Ciki", "Permen", "Biskuit", "Air mineral", "Roti", "Jamu", "Teh botol",
    "Kerupuk", "Rengginang", "Kopi susu", "Minuman energi", "Soda",
    "Susu kotak", "Es krim", "Kurma", "Sirup",
    "E-Wallet", "2 GB", "5 GB", "10 GB", "Token listrik",
]
# =========================================================================


# ---------- 1. Alat bantu teks ----------
def rapikan(teks):
    """'Es krim' -> 'eskrim' (huruf kecil, tanpa spasi/simbol)."""
    return re.sub(r"[^a-z0-9]", "", teks.lower())


def mirip(a, b):
    """Seberapa mirip dua teks, 0.0 sampai 1.0."""
    return difflib.SequenceMatcher(None, rapikan(a), rapikan(b)).ratio()


def cocokkan_barang(teks):
    """Teks hasil OCR (kadang typo) -> nama barang yang benar, atau None."""
    terbaik = max(BARANG, key=lambda nama: mirip(teks, nama))
    return terbaik if mirip(teks, terbaik) >= 0.75 else None


# ---------- 2. Membaca layar (OCR) ----------
ocr = RapidOCR()


def baca_layar(gambar):
    """Return daftar teks di layar beserta posisinya."""
    skala = 2.0 if gambar.shape[1] < 1400 else 1.0  # layar kecil -> perbesar dulu
    if skala != 1.0:
        gambar = cv2.resize(gambar, None, fx=skala, fy=skala, interpolation=cv2.INTER_CUBIC)
    hasil, _ = ocr(gambar, use_cls=False)
    semua = []
    for titik, teks, _skor in hasil or []:
        xs = [p[0] / skala for p in titik]
        ys = [p[1] / skala for p in titik]
        semua.append({"teks": teks.strip(),
                      "x": (min(xs) + max(xs)) / 2, "y": (min(ys) + max(ys)) / 2,
                      "kiri": min(xs), "kanan": max(xs), "tinggi": max(ys) - min(ys)})
    return semua


def cari_teks(semua, target, batas=0.8):
    for t in semua:
        if mirip(t["teks"], target) >= batas:
            return t
    return None


# ---------- 3. Membaca kertas PESANAN ----------
POLA_JUMLAH = re.compile(r"(\d{1,2})\s*/\s*(\d{1,2})")   # contoh: "0/1"


def di_kertas_pesanan(t, judul):
    lebar = judul["kanan"] - judul["kiri"]
    return (judul["kiri"] - lebar < t["x"] < judul["kanan"] + 1.5 * lebar
            and judul["y"] < t["y"] < judul["y"] + 15 * judul["tinggi"])


def baca_pesanan(semua):
    """Return ([(nama, sudah, total), ...], teks_judul_PESANAN)."""
    judul = cari_teks(semua, "PESANAN")
    if judul is None:
        return [], None
    pesanan = []
    for t in semua:
        m = POLA_JUMLAH.search(t["teks"])
        if not m or not di_kertas_pesanan(t, judul):
            continue
        nama_teks = t["teks"][:m.start()]
        if len(rapikan(nama_teks)) < 2:
            # nama barang terbaca sebagai teks terpisah di kiri angka, di baris yang sama
            sebaris = [b for b in semua if b is not t and di_kertas_pesanan(b, judul)
                       and abs(b["y"] - t["y"]) < judul["tinggi"] and b["x"] < t["x"]]
            if not sebaris:
                continue
            nama_teks = max(sebaris, key=lambda b: b["x"])["teks"]
        nama = cocokkan_barang(nama_teks)
        if nama:
            pesanan.append((nama, int(m.group(1)), int(m.group(2))))
    return pesanan, judul


# ---------- 4. Mencari posisi barang di rak ----------
def cari_posisi_barang(semua, judul):
    """Return {nama: (x, y)} titik klik ikon barang.
    Label nama ada di BAWAH ikon, jadi kita klik sedikit di atas label."""
    label = {}
    for t in semua:
        nama = cocokkan_barang(t["teks"])
        if not nama or (judul and di_kertas_pesanan(t, judul)):
            continue
        if nama not in label or t["y"] > label[nama]["y"]:  # ambil label paling bawah
            label[nama] = t
    return {nama: (t["x"], t["y"] - 2.5 * t["tinggi"]) for nama, t in label.items()}


# ---------- 5. Dialog utang & ajakan mini-game ----------
def cek_dialog(semua):
    """Return (tombol, keterangan) kalau ada dialog, atau (None, None)."""
    gabungan = " ".join(rapikan(t["teks"]) for t in semua)
    if "mintangutang" in gabungan:
        nama_tombol = "Kasih utang" if TERIMA_UTANG else "Tolak"
        return cari_teks(semua, nama_tombol), f"Minta ngutang -> {nama_tombol}"
    nanti = cari_teks(semua, "Nanti saja")
    if nanti and (cari_teks(semua, "Main") or "minigame" in gabungan):
        return nanti, "Ajakan mini-game -> Nanti saja"
    return None, None


# ---------- 6. Program utama ----------
def pilih_jendela():
    cocok = [w for w in gw.getWindowsWithTitle(JUDUL_JENDELA) if w.width > 300]
    if len(cocok) != 1:
        print(f"Ada {len(cocok)} jendela yang judulnya mengandung '{JUDUL_JENDELA}':")
        for w in cocok:
            print("  -", w.title)
        print("Ubah JUDUL_JENDELA di atas file ini supaya hanya cocok dengan jendela game.")
        sys.exit(1)
    return cocok[0]


def main():
    try:  # supaya posisi klik tepat walau Windows memakai scaling 125%/150%
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    jendela = pilih_jendela()
    print(f"Jendela game: '{jendela.title}'")
    print("MODE UJI (tidak mengklik)" if UJI_COBA else "Bot jalan. Ctrl+C untuk berhenti.")
    layar = mss.mss()
    posisi = {}          # nama barang -> (x, y)
    terakhir_klik = {}   # nama barang -> waktu terakhir diklik

    def klik(area, x, y):
        if not UJI_COBA:
            pyautogui.click(area["left"] + x, area["top"] + y)

    while True:
        # pengaman: hanya bekerja saat jendela game sedang di depan
        aktif = gw.getActiveWindow()
        if aktif is None or aktif.title != jendela.title:
            time.sleep(0.3)
            continue

        area = {"left": jendela.left, "top": jendela.top,
                "width": jendela.width, "height": jendela.height}
        gambar = cv2.cvtColor(np.array(layar.grab(area)), cv2.COLOR_BGRA2BGR)
        semua = baca_layar(gambar)

        tombol, keterangan = cek_dialog(semua)
        if tombol:
            print(">>", keterangan)
            klik(area, tombol["x"], tombol["y"])
            time.sleep(0.6)
            continue

        pesanan, judul = baca_pesanan(semua)
        posisi.update(cari_posisi_barang(semua, judul))

        for nama, sudah, total in pesanan:
            kurang = total - sudah
            if kurang <= 0 or time.time() - terakhir_klik.get(nama, 0) < 1.5:
                continue  # sudah lengkap, atau baru diklik (tunggu angkanya berubah)
            if nama not in posisi:
                print(f"[!] '{nama}' belum ketemu di rak")
                continue
            x, y = posisi[nama]
            print(f"Pesanan {nama} {sudah}/{total} -> klik {kurang}x")
            for _ in range(kurang):
                klik(area, x, y)
                time.sleep(JEDA_KLIK)
            terakhir_klik[nama] = time.time()

        time.sleep(0.1)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, pyautogui.FailSafeException):
        print("\nBot berhenti.")
