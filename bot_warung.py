"""
Bot Warung Life Simulator - auto melayani pesanan pembeli.

Cara kerja:
  1. Kalibrasi (sekali, baca seluruh layar): setiap barang dikenali dari
     label namanya + angka stok di pojok ikonnya. Tidak tergantung tata
     letak, jadi tetap jalan walau panel berubah saat naik level.
  2. Setelah kotak "PESANAN" ketemu, bot HANYA membaca area kotak itu
     (jauh lebih cepat), lalu mengklik barang yang belum terpenuhi.

Hotkey:  F8 = pause/lanjut,  F9 = berhenti.
Darurat: gerakkan mouse ke pojok kiri-atas layar (failsafe pyautogui).

Pemakaian:
  python bot_warung.py                     # jalankan bot
  python bot_warung.py --dry-run           # hanya baca & tampilkan, tanpa klik
  python bot_warung.py --test gambar.png   # uji dari screenshot (tanpa game)
  python bot_warung.py --window "Judul"    # kalau judul jendela game berbeda
"""
import argparse
import difflib
import os
import re
import sys
import time
from dataclasses import dataclass, replace

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

# Daftar barang yang dikenal (untuk koreksi typo OCR). Barang baru yang
# belum ada di sini tetap bisa dipakai selama labelnya punya angka stok.
KNOWN_ITEMS = [
    "Mie goreng", "Mie rebus", "Telur", "Kopi sachet", "Beras", "Buku tulis",
    "Makanan kucing", "Sayuran", "Obat", "Galon", "LPG 3 kg", "Gula",
    "Teh celup", "Minyak goreng", "Sabun mandi", "Deterjen",
    "Ciki", "Permen", "Biskuit", "Air mineral", "Roti", "Jamu", "Teh botol",
    "Kerupuk", "Rengginang", "Kopi susu", "Minuman energi", "Soda",
    "Susu kotak", "Es krim", "Kurma", "Sirup",
    "E-Wallet", "2 GB", "5 GB", "10 GB", "Token listrik",
    # UI baru (nama panjang bisa terbagi 2 baris)
    "Wipol", "Sunlight", "Rinso", "Molto", "Garam Segitiga Emas",
    "Minyak 1L Segitiga Emas", "Granita Teh Tarik", "Granita Cappucino",
    "Top-up DANA 50 ribu",
]


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


NORM_ITEMS = {norm(n): n for n in KNOWN_ITEMS}


def best_item(text: str):
    """(nama barang dikenal paling mirip, rasio kemiripan)."""
    t = norm(text)
    if not t:
        return None, 0.0
    if t in NORM_ITEMS:
        return NORM_ITEMS[t], 1.0
    best, best_r = None, 0.0
    for k, name in NORM_ITEMS.items():
        r = difflib.SequenceMatcher(None, t, k).ratio()
        if r > best_r:
            best, best_r = name, r
    return best, best_r


def match_item(text: str, min_ratio: float = 0.75):
    """Cocokkan teks OCR (bisa typo) ke nama barang yang dikenal."""
    best, r = best_item(text)
    return best if r >= min_ratio else None


# ------------------------------------------------------------------- OCR ---
@dataclass
class Box:
    text: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def cx(self):
        return (self.x1 + self.x2) / 2

    @property
    def cy(self):
        return (self.y1 + self.y2) / 2

    @property
    def h(self):
        return self.y2 - self.y1

    @property
    def w(self):
        return self.x2 - self.x1


_ocr_engine = None


def _set_det_limit(engine, side, typ):
    """Atur ukuran gambar untuk deteksi teks. Bawaan RapidOCR memperbesar
    gambar kecil sampai min 736 px -> lambat untuk potongan kecil."""
    try:
        for op in engine.text_detector.preprocess_op:
            if hasattr(op, "limit_side_len"):
                op.limit_side_len, op.limit_type = side, typ
    except Exception:
        pass


def run_ocr(img_bgr, scale=None, offset=(0, 0), fast=False, det=None) -> list:
    """OCR gambar. Koordinat dikembalikan dalam skala asli + offset.
    fast=True untuk potongan kecil (kertas pesanan): tanpa pembesaran."""
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    _set_det_limit(_ocr_engine, *(det or ((480, "max") if fast else (736, "min"))))
    if scale is None:
        scale = 2.0 if img_bgr.shape[1] < 1400 else 1.0
    img = cv2.resize(img_bgr, None, fx=scale, fy=scale,
                     interpolation=cv2.INTER_CUBIC) if scale != 1 else img_bgr
    res, _ = _ocr_engine(img, use_cls=False)
    ox, oy = offset
    boxes = []
    for pts, text, _score in res or []:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        boxes.append(Box(text.strip(), min(xs) / scale + ox, min(ys) / scale + oy,
                         max(xs) / scale + ox, max(ys) / scale + oy))
    return boxes


BADGE_RE = re.compile(r"^\d{1,3}\b")
PRICE_RE = re.compile(r"\d[\d.,:]*\d{3}")


def is_numeric_text(t):
    return bool(re.fullmatch(r"[\d.,:\s/]+\w?", t))


def find_wrap(text, a, cands, skip=()):
    """Index kotak di `cands` yang merupakan baris ke-2 dari nama `text`
    (kotak `a`), misal 'Granita Teh' + 'Tarik'. Hanya digabung kalau hasil
    gabungan lebih cocok dengan nama barang yang dikenal."""
    best_j, best_r = None, max(best_item(text)[1], 0.84)
    for j, b in enumerate(cands):
        if j in skip or b is a:
            continue
        gap = b.y1 - a.y2
        if not (-0.35 * a.h < gap < 0.8 * a.h and abs(b.h - a.h) < 0.5 * a.h):
            continue
        if min(abs(b.cx - a.cx), abs(b.x1 - a.x1)) > 1.5 * a.h:
            continue
        r = best_item(text + " " + b.text)[1]
        if r > best_r:
            best_j, best_r = j, r
    return best_j


def merge_wrapped(boxes):
    """Gabungkan nama barang yang terbagi 2 baris. Kotak hasil memakai
    posisi & ukuran baris pertama, hanya teksnya yang digabung."""
    boxes = sorted(boxes, key=lambda b: b.cy)
    out, used = [], set()
    for i, a in enumerate(boxes):
        if i in used:
            continue
        j = find_wrap(a.text, a, boxes, skip=used | {i})
        if j is not None:
            used.add(j)
            a = replace(a, text=a.text + " " + boxes[j].text)
        out.append(a)
    return out


# ------------------------------------------------------------- pesanan ---
def find_pesanan(boxes):
    for b in boxes:
        if difflib.SequenceMatcher(None, norm(b.text), "pesanan").ratio() >= 0.8:
            return b
    return None


def watch_roi(hdr, img_w, img_h):
    """Area yang dipantau terus. Dibuat tinggi ke atas & bawah karena kotak
    PESANAN bisa memanjang (tulisan PESANAN ikut bergeser) saat isinya banyak."""
    x1, _, x2, _ = order_roi(hdr, img_w, img_h)
    y1 = max(0, int(hdr.y1 - 10 * hdr.h))
    y2 = min(img_h, int(hdr.y2 + 20 * hdr.h))
    return x1, y1, x2, y2


def order_roi(hdr, img_w, img_h):
    """Area kotak pesanan (x1, y1, x2, y2) berdasarkan tulisan PESANAN."""
    x1 = max(0, int(hdr.x1 - 0.9 * hdr.w))
    x2 = min(img_w, int(hdr.x2 + 1.4 * hdr.w))
    y1 = max(0, int(hdr.y1 - 0.5 * hdr.h))
    y2 = min(img_h, int(hdr.y2 + 12 * hdr.h))
    return x1, y1, x2, y2


def find_note(img, region):
    """Cari kertas pesanan kuning di dalam region (cepat, ~5 ms).
    Return (x1, y1, x2, y2) atau None."""
    rx1, ry1, rx2, ry2 = region
    roi = img[ry1:ry2, rx1:rx2]
    if roi.size == 0:
        return None
    k = 4
    small = cv2.resize(roi, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 50, 150), (35, 200, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = st[i]
    if area < 0.03 * mask.size or w < 10 or h < 6:
        return None
    pad = 2
    H, W = img.shape[:2]
    return (max(0, rx1 + (x - pad) * k), max(0, ry1 + (y - pad) * k),
            min(W, rx1 + (x + w + pad) * k), min(H, ry1 + (y + h + pad) * k))


def thumb(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (48, 32), interpolation=cv2.INTER_AREA).astype(np.int16)


# angka "x/y" boleh diikuti keterangan, misal "1/2 (stok)"
COUNT_RE = re.compile(r"([0-9OoIl]{1,2})\s*/\s*([0-9OoIl]{1,2})(?!\d)")
NOTE_WORDS = {"stok", "habis", "stock"}


def last_count(text):
    ms = list(COUNT_RE.finditer(text))
    return ms[-1] if ms else None


def to_int(s):
    return int(s.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1"))


def parse_order(boxes):
    """Return (list[(nama, sudah, total)], box_PESANAN).
    Setiap angka 'x/y' dipasangkan dengan nama barang terdekat di kirinya,
    jadi tahan terhadap kertas pesanan yang miring / baris yang gagal dibaca."""
    hdr = find_pesanan(boxes)
    if hdr is None:
        return [], None
    x1, y1, x2, y2 = order_roi(hdr, 10 ** 6, 10 ** 6)
    y2 = hdr.y2 + 25 * hdr.h  # pesanan bisa sampai 6+ baris
    cand = [b for b in boxes if b is not hdr and b.x1 > x1 and b.cx < x2
            and hdr.y2 - 0.2 * hdr.h < b.cy < y2]

    counts, names = [], []
    for b in cand:
        m = last_count(b.text)
        if m:
            counts.append((b, m))
        elif (len(norm(b.text)) >= 2 and not is_numeric_text(b.text)
              and norm(b.text) not in NOTE_WORDS):
            names.append(b)
    names = merge_wrapped(names)  # nama 2 baris, misal 'Granita Teh' + 'Tarik'

    items, used = [], set()
    for b, m in sorted(counts, key=lambda t: t[0].cy):
        raw = re.sub(r"\((stok|habis)\)?", " ", b.text[: m.start()], flags=re.I)
        raw = re.sub(r"[^A-Za-z0-9 .-]", " ", raw).strip()
        if len(norm(raw)) >= 2:  # nama satu kotak dgn angka; baris ke-2 terpisah?
            j = find_wrap(raw, b, names, skip=used)
            if j is not None:
                used.add(j)
                raw += " " + names[j].text
        else:  # nama ada di kotak teks terpisah
            best, best_d = None, 1e9
            for i, nb in enumerate(names):
                dy = abs(nb.cy - b.cy)
                if i in used or nb.cx > b.cx or dy > 0.9 * hdr.h:
                    continue
                d = dy * 3 + (b.x1 - nb.x2)
                if d < best_d:
                    best, best_d = i, d
            if best is None:
                continue
            used.add(best)
            raw = names[best].text
        name = match_item(raw) or raw
        items.append((name, to_int(m.group(1)), to_int(m.group(2))))
    return items, hdr


# ----------------------------------------------------------- kalibrasi ---
# panel barang: (judul, lebar ke kiri/kanan, tinggi ke bawah) dalam satuan
# lebar tulisan judul -> label barang hanya diambil dari dalam panel
PANEL_HEADERS = [("DAPUR & RUMAH TANGGA", 1.35, 2.1),
                 ("MINUMAN & CAMILAN", 1.5, 2.4),
                 ("KONTER PULSA", 2.3, 1.0)]


def panel_areas(boxes):
    areas = []
    for title, kx, ky in PANEL_HEADERS:
        best, best_r = None, 0.0
        for b in boxes:
            r = difflib.SequenceMatcher(None, norm(b.text), norm(title)).ratio()
            if r > best_r:
                best, best_r = b, r
        if best is not None and best_r >= 0.75:
            areas.append((best.cx - kx * best.w, best.y2, best.cx + kx * best.w,
                          best.y2 + ky * best.w))
    return areas


def calibrate(boxes):
    """Return dict nama -> (x, y) titik klik ikon barang.
    Kosong kalau panel warung tidak terlihat (sedang di layar lain)."""
    areas = panel_areas(boxes)
    if not areas:
        return {}

    def in_roi(b):  # di luar semua panel -> abaikan
        return not any(x1 < b.cx < x2 and y1 < b.cy < y2 for x1, y1, x2, y2 in areas)

    badges = [b for b in boxes if BADGE_RE.match(b.text) and "." not in b.text
              and b.w < 3 * b.h and not in_roi(b)]
    texts = merge_wrapped([b for b in boxes if not is_numeric_text(b.text)
                           and len(norm(b.text)) >= 2 and not in_roi(b)])

    def badge_for(lab):
        """Angka stok: di atas label, sedikit ke kanan."""
        best, best_d = None, 1e9
        for g in badges:
            dy = lab.cy - g.cy
            dx = g.cx - lab.cx
            if 1.2 * lab.h < dy < 5 * lab.h and -1.0 * lab.h < dx < 4.5 * lab.h:
                d = abs(dy) + abs(dx)
                if d < best_d:
                    best, best_d = g, d
        return best

    # kandidat label: nama barang dikenal, atau teks apa pun yang punya badge
    cands = {}
    for b in texts:
        name = match_item(b.text)
        badge = badge_for(b)
        if not name and badge is None:
            continue
        name = name or b.text
        cands.setdefault(name, []).append((b, badge))

    # label asli selalu di BAWAH ikon; label mini / teks di dalam ikon ada
    # di atasnya -> kalau nama muncul lebih dari sekali, ambil yang terbawah
    chosen = {n: max(v, key=lambda t: t[0].cy) for n, v in cands.items()}
    if not chosen:
        return {}
    med_h = float(np.median([b.h for b, _ in chosen.values()]))
    chosen = {n: v for n, v in chosen.items() if 0.7 * med_h <= v[0].h <= 1.5 * med_h}

    # titik ikon = antara badge (atas) dan label (bawah)
    ratios = []
    for b, g in chosen.values():
        if g is not None:
            icon_y = 0.65 * g.cy + 0.35 * b.cy
            ratios.append((b.cy - icon_y) / b.h)
    ratio = float(np.median(ratios)) if ratios else 2.5

    LAST_STOCKS.clear()
    for name, (b, g) in chosen.items():
        if g is not None:
            d = re.match(r"\d+", g.text)
            if d:
                LAST_STOCKS[name] = int(d.group())
    positions = {}
    for name, (b, g) in chosen.items():
        y = 0.65 * g.cy + 0.35 * b.cy if g is not None else b.cy - ratio * b.h
        positions[name] = (b.cx, y)
    return positions


def lookup(positions, name):
    if name in positions:
        return name
    best, best_r = None, 0.0
    for k in positions:
        r = difflib.SequenceMatcher(None, norm(k), norm(name)).ratio()
        if r > best_r:
            best, best_r = k, r
    if best_r >= 0.75:
        return best
    # baris ke-2 nama tidak terbaca: 'Granita Teh' -> 'Granita Teh Tarik'
    n = norm(name)
    pre = [k for k in positions if len(n) >= 4 and norm(k).startswith(n)]
    return pre[0] if len(pre) == 1 else None


# -------------------------------------------------------------- dialog ---
MONEY_RE = re.compile(r"rp\s*([\d.,]+)", re.I)


def find_btn(boxes, label, min_ratio=0.85):
    """Kotak teks yang isinya (hampir) persis `label` (untuk tombol)."""
    best, best_r = None, 0.0
    for b in boxes:
        r = difflib.SequenceMatcher(None, norm(b.text), norm(label)).ratio()
        if r > best_r:
            best, best_r = b, r
    return best if best_r >= min_ratio else None


def detect_dialog(boxes, max_utang):
    """Return (jenis, tombol_box, info) atau None.
    - utang   : 'MINTA NGUTANG' -> Tolak jika belanja > max_utang
    - minigame: ajakan mini-game -> 'Nanti saja'"""
    texts = [norm(b.text) for b in boxes]
    if any("mintangutang" in t for t in texts):
        tolak, kasih = find_btn(boxes, "Tolak"), find_btn(boxes, "Kasih utang")
        amount = None
        for b in sorted(boxes, key=lambda b: "belanja" not in norm(b.text)):
            m = MONEY_RE.search(b.text)
            if m:
                digits = re.sub(r"[^\d]", "", m.group(1))
                if digits:
                    amount = int(digits)
                    break
        if amount is None or not (tolak and kasih):
            return ("utang?", None, amount)
        return ("utang", tolak if amount > max_utang else kasih, amount)
    nanti = find_btn(boxes, "Nanti saja")
    if nanti and (find_btn(boxes, "Main") or any("minigame" in t for t in texts)):
        return ("minigame", nanti, None)
    return None


def dialog_area(img):
    """Potongan tengah layar tempat dialog muncul + skala OCR."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(w * 0.12), int(h * 0.15), int(w * 0.88), int(h * 0.85)
    scale = min(1.0, 700 / (x2 - x1))  # diperkecil supaya OCR cepat
    return img[y1:y2, x1:x2], scale, (x1, y1)


def dialog_visible(img, thr=0.3):
    """Cek super cepat (~1 ms): dialog = kotak hitam besar di tengah layar."""
    h, w = img.shape[:2]
    c = img[int(h * .3):int(h * .7), int(w * .3):int(w * .7)]
    c = cv2.resize(c, None, fx=.25, fy=.25)
    v = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[..., 2]
    return float((v < 45).mean()) > thr


def describe(d, max_utang):
    kind, btn, info = d
    if kind == "utang":
        return (f"Utang Rp{info:,} -> " + ("TOLAK" if info > max_utang else "KASIH UTANG")).replace(",", ".")
    if kind == "utang?":
        return "Dialog utang, tapi nominal/tombol tidak terbaca -> menunggu Anda"
    return "Ajakan mini-game -> NANTI SAJA"


# ---------------------------------------------------------- belanja stok ---
STOK_RE = re.compile(r"stok\s*(\d+)\s*/\s*(\d+)", re.I)
RP_RE = re.compile(r"rp\s*([\d.,:]+)", re.I)
LAST_STOCKS = {}  # nama -> stok, dari angka di pojok ikon panel warung


def rp_value(text):
    m = RP_RE.search(text)
    if not m:
        return None
    d = re.sub(r"[^\d]", "", m.group(1))
    return int(d) if d else None


def parse_shop(boxes, img_w):
    """Kartu barang di 'Belanja Online'. Return list dict(name, stock, price, plus5)."""
    plus5 = [b for b in boxes if re.fullmatch(r"\+?\s*5", b.text.strip())]
    cards = []
    for sb in boxes:
        m = STOK_RE.search(sb.text)
        if not m:
            continue
        h = sb.h
        above = [b for b in boxes if b is not sb and b.cy < sb.cy and sb.cy - b.cy < 5 * h
                 and abs(b.x1 - sb.x1) < 2 * h]
        names = [b for b in above if not RP_RE.search(b.text) and "promo" not in norm(b.text)
                 and "viaagen" not in norm(b.text) and not STOK_RE.search(b.text)
                 and re.search(r"[A-Za-z]{2}", b.text)]
        name_box = min(names, key=lambda b: b.cy) if names else None
        price = next((rp_value(b.text) for b in sorted(above, key=lambda b: -b.cy)
                      if rp_value(b.text)), None)
        btns = [b for b in plus5 if b.x1 > sb.x1 and b.x1 - sb.x1 < 0.2 * img_w
                and 0 < b.cy - sb.cy < 4.5 * h]
        btn = min(btns, key=lambda b: b.cy - sb.cy) if btns else None
        if name_box is not None:
            cards.append(dict(name=name_box.text, stock=int(m.group(1)), price=price,
                              plus5=btn, y=sb.cy, x=sb.cx))
    cards.sort(key=lambda c: (round(c["y"] / 40), c["x"]))
    return cards


def money_in_drawer(boxes):
    for b in boxes:
        if "laci" in norm(b.text):
            return rp_value(b.text)
    return None


def find_text(boxes, part):
    """Kotak teks yang MENGANDUNG `part` (setelah dinormalisasi)."""
    p = norm(part)
    for b in boxes:
        if p in norm(b.text):
            return b
    return None


# ---------------------------------------------------------------- misi ---
MISSION_BTN_RE = re.compile(r"\(\s*\+\s*Rp", re.I)


def detect_mission(boxes):
    """Return (jenis, box) untuk alur Kerja Sampingan:
    game  : mini-game sudah tampil (ada tombol 'Jeda')
    pilih : dialog pilihan -> box pilihan nomor 1 (di atas 'Nanti saja')
    mulai : tombol kanan bawah seperti 'Antar pesanan (+Rp50.000)'
    ikuti : tombol 'Ikuti' di panel Kerja Sampingan"""
    if find_btn(boxes, "Jeda"):
        return ("game", None)
    nanti = find_btn(boxes, "Nanti saja")
    if nanti and not find_btn(boxes, "Main"):
        best, best_dy = None, 1e9
        for b in boxes:
            dy = nanti.cy - b.cy
            if (b is not nanti and abs(b.x1 - nanti.x1) < 1.5 * nanti.h
                    and 0.5 * nanti.h < dy < 4 * nanti.h and dy < best_dy):
                best, best_dy = b, dy
        if best is not None:
            return ("pilih", best)
    for b in boxes:
        if MISSION_BTN_RE.search(b.text):
            return ("mulai", b)
    ikuti = find_btn(boxes, "Ikuti")
    if ikuti:
        return ("ikuti", ikuti)
    return None


REWARD_RE = re.compile(r"(?<!\d)(x\s*2|2\s*x|×\s*2)(?!\d)", re.I)


def find_reward(boxes):
    """Tombol hadiah x2 setelah misi: teks pendek berisi 'x2'/'2x', paling kanan."""
    cands = [b for b in boxes if REWARD_RE.search(b.text) and len(b.text) <= 40]
    return max(cands, key=lambda b: b.cx) if cands else None


# --------------------------------------------- mini-game rengginang ---
def rg_find_plate(img):
    """Piring biru = patokan posisi & skala. Return (cx, cy, r, hsv) atau None."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    k = 4
    small = cv2.resize(hsv, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_NEAREST)
    m = cv2.inRange(small, (95, 60, 120), (115, 255, 255))
    n, _, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = st[i]
    if w * k < img.shape[1] * 0.12 or not (0.8 < w / max(h, 1) < 1.25):
        return None
    if area < 0.25 * w * h:  # cuma garis tepi (misal bingkai panel biru), bukan piring
        return None
    return ((x + w / 2) * k, (y + h / 2) * k, w * k / 2, hsv)


def _rg_blobs(hsv, cx, cy, rad, mask_fn, min_area):
    H, W = hsv.shape[:2]
    x1, y1 = int(max(0, cx - rad)), int(max(0, cy - rad))
    x2, y2 = int(min(W, cx + rad)), int(min(H, cy + rad))
    sub = hsv[y1:y2, x1:x2]
    if sub.size == 0:
        return []
    circ = np.zeros(sub.shape[:2], np.uint8)
    cv2.circle(circ, (int(cx - x1), int(cy - y1)), int(rad), 255, -1)
    m = cv2.bitwise_and(mask_fn(sub), circ)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out.append((x1 + cen[i][0], y1 + cen[i][1], sub[lab == i].mean(0)))
    return out


# posisi slot relatif terhadap pusat tampah / wajan (satuan: jari-jari piring)
TAMPAH_SLOTS = [(-0.012, -0.674), (0.558, -0.345), (0.55, 0.309), (-0.016, 0.638),
                (-0.595, 0.313), (-0.578, -0.354),  # 6 lingkaran luar dulu
                (-0.007, -0.007)]                    # tengah terakhir
TAMPAH_REF = [(-0.29, -0.18), (0.275, -0.176), (0.0, 0.32)]  # titik anyaman kosong
WAJAN_SLOTS = [(-0.243, -0.086), (0.23, -0.007)]
WAJAN_REF = (0.0, 0.30)  # titik minyak
_rg_recent = {}  # slot -> waktu terakhir diisi bot (animasi belum selesai)


def _patch_v(hsv, x, y, rad):
    H, W = hsv.shape[:2]
    x, y, rad = int(x), int(y), max(2, int(rad))
    sub = hsv[max(0, y - rad):min(H, y + rad), max(0, x - rad):min(W, x + rad)]
    return sub[..., 2] if sub.size else np.zeros((1, 1))


def _rg_kind(mean, plate_v):
    _h, s, v = mean
    if v < 0.85 * plate_v:  # relatif terhadap piring -> tahan perubahan cahaya
        return "gosong"
    if s < 80:
        return "putih"
    return "oranye"


def _free_slot(name, slots, filled_fn, cx, cy, r):
    now = time.time()
    for i, (dx, dy) in enumerate(slots):
        if now - _rg_recent.get((name, i), 0) < 0.8:
            continue
        x, y = cx + dx * r, cy + dy * r
        if not filled_fn(x, y):
            return i, (x, y)
    return None, None


def rg_plan(img):
    """Tentukan 1 langkah drag berikutnya.
    Return ((dari, ke, keterangan, slot) | None, mini-game terlihat?)."""
    geo = rg_find_plate(img)
    if geo is None:
        return None, False
    cx, cy, r, hsv = geo
    area = 3.14 * (0.23 * r) ** 2  # luas 1 rengginang
    tx, ty = cx + 3.286 * r, cy + 0.312 * r      # pusat tampah
    wx, wy = cx + 1.47 * r, cy + 1.06 * r        # pusat wajan
    ember = (cx - 0.881 * r, cy + 1.235 * r)

    # --- kondisi piring ---
    plate_v = float(np.median(_patch_v(hsv, cx, cy - 0.75 * r, 0.06 * r)))
    plate = _rg_blobs(hsv, cx, cy, 0.92 * r, lambda s: cv2.bitwise_and(
        cv2.bitwise_not(cv2.inRange(s, (90, 40, 0), (120, 255, 255))),
        cv2.inRange(s, (0, 0, 80), (180, 255, 255))), 0.3 * area)
    kinds = [(_rg_kind(m, plate_v), x, y) for x, y, m in plate]

    # --- kondisi wajan ---
    oil_v = float(np.median(_patch_v(hsv, wx + WAJAN_REF[0] * r, wy + WAJAN_REF[1] * r, 0.05 * r)))
    pan_thr = min(250, oil_v + 60)
    pan = _rg_blobs(hsv, wx, wy, 0.42 * r,
                    lambda s: cv2.inRange(s, (0, 0, pan_thr), (180, 255, 255)), 0.3 * area)

    # --- kondisi tampah ---
    ref_v = float(np.median(np.concatenate([
        _patch_v(hsv, tx + dx * r, ty + dy * r, 0.05 * r).ravel() for dx, dy in TAMPAH_REF])))

    def tampah_filled(x, y):
        v = _patch_v(hsv, x, y, 0.15 * r)
        return float((v > ref_v + 35).mean()) > 0.35

    def pan_filled(x, y):
        return any(abs(px - x) < 0.18 * r and abs(py - y) < 0.18 * r for px, py, _ in pan)

    def to_tampah(src, why):
        i, dst = _free_slot("tampah", TAMPAH_SLOTS, tampah_filled, tx, ty, r)
        return ("drag", src, dst, why, ("tampah", i)) if dst else None

    for x, y, mean in pan:  # 1. selamatkan yang sudah matang di wajan
        if mean[1] > 110:
            a = to_tampah((x, y), "wajan -> tampah (matang)")
            if a:
                return a, True
    for kind, x, y in kinds:  # 2. gosong -> ember
        if kind == "gosong":
            return ("drag", (x, y), ember, "gosong -> ember", None), True
    for kind, x, y in kinds:  # 3. matang -> slot tampah yang kosong
        if kind == "oranye":
            a = to_tampah((x, y), "matang -> tampah")
            if a:
                return a, True
            break  # tampah penuh -> tunggu tampah baru
    for kind, x, y in kinds:  # 4. setengah matang -> slot wajan yang kosong
        if kind == "putih":
            i, dst = _free_slot("wajan", WAJAN_SLOTS, pan_filled, wx, wy, r)
            if dst:
                return ("drag", (x, y), dst, "setengah matang -> wajan", ("wajan", i)), True
            break
    return None, True


def rg_mark(slot):
    if slot is not None:
        _rg_recent[slot] = time.time()


# -------------------------------------------- mini-game angkut semen ---
_sm = {}


def sm_reset():
    _sm.clear()
    _sm.update(hist=[], drop_t=0.0, drop_x=None, drop_v=0.0, k=0.06,
               hang_y=None, last_diff=None, learned=0)


sm_reset()


def _sm_detect(img):
    """Label biru 'SEMEN' (semua karung) + roda gerobak. Koordinat skala asli."""
    f = 2
    small = cv2.resize(img, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    W = small.shape[1]
    m = cv2.inRange(hsv, (100, 150, 80), (125, 255, 230))
    n, _, st, cen = cv2.connectedComponentsWithStats(m)
    labels = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 2.5e-4 * W * W and 2.0 < w / max(h, 1) < 7.0:
            labels.append((cen[i][0] * f, cen[i][1] * f, w * f, h * f))
    if not labels:
        return [], None, None
    lw = float(np.median([l[2] for l in labels]))
    dark = cv2.inRange(hsv, (0, 0, 0), (180, 255, 60))
    n, _, st, cen = cv2.connectedComponentsWithStats(dark)
    wheels = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 0.06 * (lw / f) ** 2 < a < 0.6 * (lw / f) ** 2 and 0.7 < w / max(h, 1) < 1.4:
            wheels.append((cen[i][0] * f, cen[i][1] * f, a))
    cart_x = None
    wheels.sort(key=lambda t: -t[2])
    for i in range(len(wheels)):
        for j in range(i + 1, len(wheels)):
            (x1, y1, _), (x2, y2, _) = wheels[i], wheels[j]
            if abs(y1 - y2) < 0.3 * lw and 1.0 * lw < abs(x1 - x2) < 4 * lw:
                cart_x = (x1 + x2) / 2
                break
        if cart_x is not None:
            break
    return labels, cart_x, lw


def sm_plan(img):
    """Return (("click", (x, y), ket) | None, terlihat?)."""
    now = time.time()
    labels, cart_x, lw = _sm_detect(img)
    if not labels:
        return None, False
    lh = float(np.median([l[3] for l in labels]))
    hang = min(labels, key=lambda l: l[1])
    if _sm["hang_y"] is None or hang[1] < _sm["hang_y"]:
        _sm["hang_y"] = hang[1]
    landed = [l for l in labels if l[1] > _sm["hang_y"] + 2.5 * lh]
    top = min(landed, key=lambda l: l[1]) if landed else None

    if now < _sm["drop_t"] + 1.1:  # tunggu karung mendarat
        return None, True
    if _sm["drop_x"] is not None:  # pelajari meleset berapa
        if top is not None and abs(_sm["drop_v"]) > 0.3 * lw:
            k_new = (top[0] - _sm["drop_x"]) / _sm["drop_v"]
            if -0.2 < k_new < 1.0:
                n = _sm.get("learned", 0)
                _sm["k"] = k_new if n == 0 else 0.5 * _sm["k"] + 0.5 * k_new
                _sm["learned"] = n + 1
        _sm.update(drop_x=None, hist=[], last_diff=None)
    if abs(hang[1] - _sm["hang_y"]) > 1.5 * lh:  # karung belum siap / sedang jatuh
        return None, True
    if cart_x is None:
        return None, True

    _sm["hist"] = [h for h in _sm["hist"] if now - h[0] < 0.25] + [(now, hang[0])]
    if len(_sm["hist"]) < 3:
        return None, True
    ts = np.array([h[0] for h in _sm["hist"]])
    xs = np.array([h[1] for h in _sm["hist"]])
    v = float(np.polyfit(ts - ts[-1], xs, 1)[0])  # px/detik
    x = hang[0]
    target = cart_x if top is None else 0.5 * top[0] + 0.5 * cart_x
    diff = x + v * _sm["k"] - target
    crossed = _sm["last_diff"] is not None and np.sign(diff) != np.sign(_sm["last_diff"])
    _sm["last_diff"] = diff
    dt = float(ts[-1] - ts[-2]) if len(ts) > 1 else 0.03
    tol = max(0.05 * lw, 2, 0.55 * abs(v) * dt)  # posisi terbaik di frame ini
    if abs(diff) <= tol or (crossed and abs(diff) < 0.25 * lw):
        _sm.update(drop_t=now, drop_x=x, drop_v=v)
        return ("click", (target, hang[1] + 4 * lh),
                f"jatuhkan semen (sasaran x={target:.0f}, koreksi={_sm['k']:.2f})"), True
    return None, True


# mini-game yang dimainkan bot: nama -> (potongan judul, fungsi rencana)
AUTOPLAY_GAMES = {
    "rengginang": ("bikinrengginang", rg_plan),
    "angkut semen": ("angkutmaterial", sm_plan),
}


def autoplay_stop_file(name):
    return f"stop_autoplay_{name.replace(' ', '_')}.txt"


def detect_autoplay_game(boxes):
    texts = [norm(b.text) for b in boxes]
    for name, (key, _fn) in AUTOPLAY_GAMES.items():
        if any(key in t for t in texts):
            return name
    return None


def beep():
    try:
        import winsound
        for _ in range(3):
            winsound.Beep(1200, 250)
    except Exception:
        print("\a", end="", flush=True)


# --------------------------------------------------------------- debug ---
def draw_debug(img, positions, order, path):
    out = img.copy()
    s = max(1, img.shape[1] // 800)
    for name, (x, y) in positions.items():
        cv2.circle(out, (int(x), int(y)), 8 * s, (0, 0, 255), 2 * s)
        cv2.putText(out, name, (int(x) - 20 * s, int(y) + 20 * s),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * s, (0, 255, 255), s)
    for i, (name, done, total) in enumerate(order):
        cv2.putText(out, f"PESANAN: {name} {done}/{total}", (10, (25 + 20 * i) * s),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (0, 0, 255), 2 * s)
    cv2.imwrite(path, out)


# -------------------------------------------------------- mode uji ---
def test_mode(args):
    for path in args.test:
        print(f"=== {path}")
        img = cv2.imread(path)
        crop, sc, off = dialog_area(img)
        t = time.time()
        d = detect_dialog(run_ocr(crop, scale=sc, offset=off), args.max_utang)
        print(f"Cek dialog ({time.time() - t:.2f} dtk):",
              describe(d, args.max_utang) if d else "tidak ada",
              f"| klik di ({d[1].cx:.0f}, {d[1].cy:.0f}) '{d[1].text}'" if d and d[1] else "")
        if d:
            continue
        t = time.time()
        mb = run_ocr(img, scale=1.0, det=(800, "max"))
        # sama seperti mode jalan: mini-game dikenali dari judulnya dulu,
        # supaya warna biru di layar warung tidak dikira mini-game
        gname = detect_autoplay_game(mb)
        if gname:
            action, visible = AUTOPLAY_GAMES[gname][1](img)
            print(f"Mini-game {gname} terdeteksi. Langkah berikut:",
                  "(tidak terlihat)" if not visible else
                  action[-1] if action and action[0] == "click" else
                  (action[3] if action else "(tunggu)"))
            continue
        ms = detect_mission(mb)
        print(f"Cek misi ({time.time() - t:.2f} dtk):",
              f"{ms[0]}" + (f" -> klik '{ms[1].text}' di ({ms[1].cx:.0f}, {ms[1].cy:.0f})"
                            if ms[1] else "") if ms else "tidak ada")
        if ms:
            continue
        t = time.time()
        boxes = run_ocr(img)
        print(f"OCR penuh: {time.time() - t:.2f} dtk")
        positions = calibrate(boxes)
        order, hdr = parse_order(boxes)
        print(f"Barang dikalibrasi ({len(positions)}):", ", ".join(sorted(positions)))
        print("Pesanan terbaca:", order or "(tidak ada)")
        if hdr:
            x1, y1, x2, y2 = watch_roi(hdr, img.shape[1], img.shape[0])
            t = time.time()
            rb = run_ocr(img[y1:y2, x1:x2], scale=2.0 if hdr.h < 20 else 1.0, offset=(x1, y1))
            print(f"OCR area pesanan: {time.time() - t:.2f} dtk ->", parse_order(rb)[0])
            note = find_note(img, (x1, y1, x2, y2))
            if note:
                n1, m1, n2, m2 = note
                run_ocr(img[m1:m2, n1:n2], scale=1.0, offset=(n1, m1), fast=True)
                t = time.time()
                rb = run_ocr(img[m1:m2, n1:n2], scale=2.0 if hdr.h < 20 else 1.0,
                             offset=(n1, m1), fast=True)
                print(f"OCR kertas pesanan (mode cepat): {time.time() - t:.2f} dtk ->",
                      parse_order(rb)[0])
            else:
                print("Kertas pesanan kuning tidak terdeteksi")
        draw_debug(img, positions, order, "debug_kalibrasi.png")


# ------------------------------------------------------ mode jalan ---
def live_mode(args):
    import ctypes
    try:  # supaya koordinat klik tepat di layar dengan scaling Windows
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    import mss
    import pyautogui
    import pygetwindow as gw
    from pynput import keyboard

    pyautogui.FAILSAFE = True
    pyautogui.PAUSE = 0

    wins = [w for w in gw.getWindowsWithTitle(args.window) if w.width > 300]
    if not wins:
        print(f"Jendela berjudul '{args.window}' tidak ditemukan. Jendela yang ada:")
        for t in sorted(set(gw.getAllTitles())):
            if t.strip():
                print("  -", t)
        print('Jalankan lagi dengan:  python bot_warung.py --window "judul"')
        sys.exit(1)
    win = wins[0]
    print(f"Jendela game: '{win.title}'")
    try:
        win.activate()
    except Exception:
        pass
    time.sleep(0.5)

    state = {"paused": False, "quit": False}

    def on_key(k):
        if k == keyboard.Key.f8:
            state["paused"] = not state["paused"]
            print(">> PAUSE" if state["paused"] else ">> LANJUT")
        elif k == keyboard.Key.f9:
            state["quit"] = True
    keyboard.Listener(on_press=on_key).start()

    sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()

    def grab():
        rect = {"left": win.left, "top": win.top,
                "width": win.width, "height": win.height}
        return cv2.cvtColor(np.array(sct.grab(rect)), cv2.COLOR_BGRA2BGR), rect

    def click(rect, x, y):
        if not args.dry_run:
            pyautogui.click(rect["left"] + x, rect["top"] + y)

    def drag(rect, src, dst):
        if args.dry_run:
            return
        pyautogui.moveTo(rect["left"] + src[0], rect["top"] + src[1])
        pyautogui.mouseDown()
        time.sleep(0.03)
        pyautogui.moveTo(rect["left"] + dst[0], rect["top"] + dst[1], duration=args.drag_time)
        time.sleep(0.03)
        pyautogui.mouseUp()

    def look(full=False):
        img, rect = grab()
        boxes = run_ocr(img) if full else run_ocr(img, scale=1.0, det=(960, "max"))
        return boxes, img, rect

    def wait_for(text, timeout=6.0, full=False, contains=False):
        end = time.time() + timeout
        while time.time() < end and not state["quit"]:
            boxes, img, rect = look(full)
            b = find_text(boxes, text) if contains else find_btn(boxes, text, 0.8)
            if b is not None:
                return b, boxes, img, rect
            time.sleep(0.3)
        return None, None, None, None

    def close_hp(reason=""):
        if reason:
            print(f"[!] Belanja stok dibatalkan: {reason}")
        boxes, img, rect = look()
        k = find_btn(boxes, "Kosongkan", 0.85)
        if k is not None and not find_text(boxes, "Keranjang kosong"):
            click(rect, k.cx, k.cy)  # jangan tinggalkan sisa di keranjang
            time.sleep(0.4)
            boxes, img, rect = look()
        b = find_btn(boxes, "TUTUP HP", 0.8)
        if b is not None:
            click(rect, b.cx, b.cy)
            time.sleep(0.6)
        # panel stok masih terbuka? klik STOK lagi untuk menutup
        b, _, _, rect = wait_for("Belanja lewat HP", 0.8)
        if b is not None:
            s_btn, _, _, rect = wait_for("STOK", 0.8)
            if s_btn is not None:
                click(rect, s_btn.cx, s_btn.cy)

    def same_item(a, b):
        ka, kb = match_item(a) or a, match_item(b) or b
        return difflib.SequenceMatcher(None, norm(ka), norm(kb)).ratio() >= 0.8

    def restock(low):
        """STOK -> Belanja lewat HP -> +5 utk stok < batas -> Checkout ->
        Pilih Kurir -> Instan -> Bayar -> Tutup HP. Dibuat secepat mungkin."""
        t0 = time.time()
        print(f">> Stok menipis ({', '.join(low)}): belanja lewat HP")
        b, _, _, rect = wait_for("STOK", 2)
        if b is None:
            print("[!] Tombol STOK tidak ketemu")
            return
        click(rect, b.cx, b.cy)
        b, _, _, rect = wait_for("Belanja lewat HP", 3)
        if b is None:
            print("[!] Tombol 'Belanja lewat HP' tidak ketemu")
            return
        click(rect, b.cx, b.cy)
        tab, boxes, img, rect = wait_for("Belanja", 4)
        if tab is None:
            return close_hp("halaman Belanja Online tidak muncul")
        click(rect, tab.cx, tab.cy)  # pastikan tab 'Belanja'
        time.sleep(0.3)

        bought, seen, total, budget = [], [], 0, None
        for _ in range(6):
            boxes, img, rect = look()
            if budget is None:
                laci = money_in_drawer(boxes)
                if laci is None:
                    return close_hp("uang di laci tidak terbaca")
                budget = laci - args.min_saldo
                k = find_btn(boxes, "Kosongkan", 0.85)
                if k is not None and not find_text(boxes, "Keranjang kosong"):
                    print("   keranjang masih berisi sisa -> kosongkan dulu")
                    click(rect, k.cx, k.cy)
                    time.sleep(0.4)
                    continue
            cards = parse_shop(boxes, img.shape[1])
            new_cards = [c for c in cards if not any(same_item(c["name"], n) for n in seen)]
            if not new_cards:
                break  # guliran gagal / sudah mentok -> jangan ulang
            done_all = False
            for c in cards:
                if not any(same_item(c["name"], n) for n in seen):
                    seen.append(c["name"])
                if c["stock"] >= args.stok_min:
                    done_all = True  # daftar urut stok terkecil -> sisanya aman
                    continue
                if c["plus5"] is None or any(same_item(c["name"], n) for n in bought):
                    continue
                cost = (c["price"] or 0) * args.stok_tambah
                if total + cost > budget:
                    print(f"   lewati {c['name']}: uang tidak cukup")
                    continue
                for _ in range(max(1, args.stok_tambah // 5)):
                    click(rect, c["plus5"].cx, c["plus5"].cy)
                    time.sleep(0.12)
                bought.append(c["name"])
                total += cost
                print(f"   + {c['name']} (stok {c['stock']}) +{args.stok_tambah}")
            if done_all:
                break
            ys = [c["y"] for c in cards]
            pyautogui.moveTo(rect["left"] + img.shape[1] / 2,
                             rect["top"] + (min(ys) + max(ys)) / 2)
            pyautogui.scroll(-5)
            time.sleep(0.4)

        if not bought:
            return close_hp("tidak ada barang yang perlu dibeli")
        b, _, _, rect = wait_for("Checkout", 2)
        if b is None:
            return close_hp("tombol Checkout tidak ketemu")
        click(rect, b.cx, b.cy)
        b, _, _, rect = wait_for("Lanjut: Pilih Kurir", 3)
        if b is None:
            return close_hp("halaman Checkout tidak muncul")
        click(rect, b.cx, b.cy)
        inst, boxes, _, rect = wait_for("Instan", 3, contains=True)
        if inst is None:
            return close_hp("pilihan kurir Instan tidak ketemu")
        click(rect, inst.cx, inst.cy)
        time.sleep(0.3)
        boxes, img, rect = look()
        tb = find_text(boxes, "Total bayar")
        total_bayar = rp_value(tb.text) if tb else None
        if total_bayar is not None and total_bayar > budget:
            return close_hp(f"total Rp{total_bayar:,} melebihi batas".replace(",", "."))
        bayar = find_btn(boxes, "Bayar", 0.9)
        if bayar is None:
            return close_hp("tombol Bayar tidak ketemu")
        click(rect, bayar.cx, bayar.cy)
        time.sleep(0.8)
        close_hp()
        print(f">> Belanja selesai: {len(bought)} barang, total "
              f"Rp{(total_bayar or total):,}".replace(",", ".")
              + f" ({time.time() - t0:.1f} dtk)")

    def handle_dialog(boxes, rect):
        d = detect_dialog(boxes, args.max_utang)
        if not d:
            return False
        print(">>", describe(d, args.max_utang))
        if d[1] is not None:
            click(rect, d[1].cx, d[1].cy)
            time.sleep(0.6)
        else:
            time.sleep(1.0)
        return True

    positions, size, roi, roi_scale = {}, None, None, 1.0
    need_full = True
    pending = {}  # nama -> [total, waktu_klik, jumlah_percobaan]
    last_dialog_check = 0.0
    last_debug = 0.0
    last_thumb, last_order, last_slow = None, [], 0.0
    last_customer = 0.0
    last_stock_check = time.time() - args.stok_interval + 10
    inactive_warned = False
    mission = {"step": None, "t": 0.0, "last_scan": 0.0, "last_ikuti": 0.0,
               "jeda_seen": 0.0}

    def mission_scan(img, rect):
        """Alur Kerja Sampingan. Bot TIDAK memainkan mini-game-nya."""
        now = time.time()
        step = mission["step"]
        if step and now - mission["t"] > 30:  # alur macet -> reset
            step = mission["step"] = None
        every = 0.8 if step else args.misi_interval
        if now - mission["last_scan"] < every:
            return False
        mission["last_scan"] = now
        found = detect_mission(run_ocr(img, scale=1.0, det=(800, "max")))
        if not found:
            return False
        kind, box = found
        if kind == "game":
            print(">> MINI-GAME MULAI: silakan main sendiri. "
                  "Bot menunggu, lalu memilih hadiah x2 otomatis.")
            mission.update(step="main", t=now, jeda_seen=now)
            beep()
            return True
        if kind == "pilih":
            if step != "pilih":  # hanya kalau dialog ini muncul karena bot
                return False
            print(f">> Misi: pilih '{box.text}'")
            click(rect, box.cx, box.cy)
            mission.update(step="game", t=now)
            time.sleep(1.0)
            return True
        if kind == "mulai":
            print(f">> Misi: klik '{box.text}'")
            click(rect, box.cx, box.cy)
            mission.update(step="pilih", t=now)
            time.sleep(1.0)
            return True
        if kind == "ikuti" and now - mission["last_ikuti"] > 60:
            print(">> Misi tersedia: klik 'Ikuti'")
            click(rect, box.cx, box.cy)
            mission.update(step="ikuti", t=now, last_ikuti=now)
            time.sleep(1.0)
            return True
        return False
    mode_utang = ("terima semua utang" if args.max_utang >= 10 ** 12 else
                  f"utang maks Rp{args.max_utang:,}".replace(",", "."))
    print(f"Bot jalan (mode: melayani pembeli + {mode_utang}). "
          "F8 = pause/lanjut, F9 = berhenti.")
    print("Auto belanja, alur misi, dan auto-play mini-game sedang NONAKTIF.")

    while not state["quit"]:
        if state["paused"]:
            time.sleep(0.2)
            continue
        # pengaman: hanya bekerja kalau jendela game ada di depan,
        # supaya tidak membaca/mengklik aplikasi lain
        try:
            act = gw.getActiveWindow()
            active = act is not None and act.title == win.title
        except Exception:
            active = True
        if not active:
            if not inactive_warned:
                print(">> Jendela game tidak aktif (tertutup aplikasi lain). Bot menunggu...")
                inactive_warned = True
            if mission["step"] == "main":
                mission["jeda_seen"] = time.time()  # jangan habiskan waktu tunggu hadiah
            time.sleep(0.3)
            continue
        if inactive_warned:
            print(">> Jendela game aktif lagi, bot lanjut.")
            inactive_warned = False
        img, rect = grab()
        cur_size = (rect["width"], rect["height"])
        if cur_size != size:  # jendela berubah ukuran -> ulang semua
            size, positions, roi, need_full = cur_size, {}, None, True

        # ---- sedang mini-game: Anda yang main, bot hanya tunggu hadiah ----
        if mission["step"] == "main":
            now = time.time()
            game = mission.get("auto")
            if game:  # bot memainkan mini-game ini
                action, visible = AUTOPLAY_GAMES[game][1](img)
                if visible:
                    mission["plate_seen"] = now
                    if action and action[0] == "drag":
                        _, src, dst, why, slot = action
                        print(f"   {game}: {why}")
                        drag(rect, src, dst)
                        rg_mark(slot)
                        time.sleep(args.drag_pause)
                    elif action and action[0] == "click":
                        _, (x, y), why = action
                        print(f"   {game}: {why}")
                        click(rect, x, y)
                    else:
                        time.sleep(0.05)
                    continue
                if now - mission["plate_seen"] < 1.5:
                    time.sleep(0.05)
                    continue
                print(f">> Mini-game {game} selesai.")
                mission.update(auto=None, auto_done=game, jeda_seen=now)
            if now - mission["last_scan"] >= 1.0:
                mission["last_scan"] = now
                boxes = run_ocr(img, scale=1.0, det=(800, "max"))
                done = mission.get("auto_done")
                if done and any("juaramingguini" in norm(b.text) for b in boxes):
                    with open(autoplay_stop_file(done), "w", encoding="utf-8") as f:
                        f.write(f"Mini-game {done} ternyata punya papan peringkat.\n"
                                "Hapus file ini kalau ingin auto-play lagi.\n")
                    print(f"[!] Ada papan 'JUARA MINGGU INI' -> auto-play {done} "
                          "dimatikan untuk seterusnya (berikutnya Anda main sendiri).")
                    mission["auto_done"] = False
                if find_btn(boxes, "Jeda"):
                    mission["jeda_seen"] = now
                    game = detect_autoplay_game(boxes)
                    if (args.autoplay and game and not mission.get("auto")
                            and not os.path.exists(autoplay_stop_file(game))):
                        print(f">> Mini-game {game}: bot yang main.")
                        sm_reset()
                        mission.update(auto=game, plate_seen=now)
                else:
                    r = find_reward(boxes)
                    if r is not None:
                        print(f">> Misi selesai: pilih hadiah '{r.text}'. Lanjut melayani.")
                        click(rect, r.cx, r.cy)
                        mission["step"] = None
                        mission["auto_done"] = False
                        time.sleep(1.0)
                        continue
                    if now - mission["jeda_seen"] > 20:
                        cv2.imwrite("debug_hadiah.png", img)
                        print("[!] Tombol hadiah x2 tidak ketemu (screenshot: "
                              "debug_hadiah.png). Lanjut melayani.")
                        mission["step"] = None
            time.sleep(0.2)
            continue

        # ---- baca seluruh layar: kalibrasi + cari kotak PESANAN ----
        if need_full or roi is None:
            t = time.time()
            boxes = run_ocr(img)
            if handle_dialog(boxes, rect):
                continue
            # [NONAKTIF] mini-game saat bot dinyalakan -- hapus tanda # untuk mengaktifkan lagi
            # if find_btn(boxes, "Jeda"):  # bot dinyalakan saat mini-game berjalan
            #     print(">> Mini-game sedang berjalan: silakan selesaikan. "
            #           "Bot menunggu, lalu memilih hadiah x2 otomatis.")
            #     now = time.time()
            #     mission.update(step="main", t=now, jeda_seen=now, last_scan=now)
            #     continue
            new_pos = calibrate(boxes)
            if new_pos and (len(new_pos) >= 20 or len(new_pos) > len(positions)):
                positions = new_pos  # ganti total, jangan campur hasil lama
            hdr = find_pesanan(boxes)
            if hdr is not None:
                roi = watch_roi(hdr, img.shape[1], img.shape[0])
                roi_scale = 2.0 if hdr.h < 20 else 1.0
            print(f"Kalibrasi ({time.time() - t:.1f} dtk): {len(positions)} barang"
                  + ("" if roi else " | menunggu kotak PESANAN..."))
            draw_debug(img, positions, [], "debug_kalibrasi.png")
            need_full = False
            continue

        # ---- baca kertas PESANAN saja (cepat) ----
        t = time.time()
        note = find_note(img, roi)
        if note is not None:
            x1, y1, x2, y2 = note
            th = thumb(img[y1:y2, x1:x2])
            if (last_thumb is not None and th.shape == last_thumb.shape
                    and np.abs(th - last_thumb).mean() < 2.5):
                order, hdr_seen, read_time = last_order, None, 0.0  # tak berubah
            else:
                roi_boxes = run_ocr(img[y1:y2, x1:x2], scale=roi_scale,
                                    offset=(x1, y1), fast=True)
                order, hdr_seen = parse_order(roi_boxes)
                read_time = time.time() - t
                if hdr_seen is None:  # bukan kertas pesanan -> cara lama
                    note = None
                else:
                    last_thumb, last_order = th, order
        if note is None:
            last_thumb, last_order = None, []
            if time.time() - last_slow < 0.8:
                order, hdr_seen, read_time = [], None, 0.0
            else:
                last_slow = time.time()
                x1, y1, x2, y2 = roi
                roi_boxes = run_ocr(img[y1:y2, x1:x2], scale=roi_scale, offset=(x1, y1))
                order, hdr_seen = parse_order(roi_boxes)
                read_time = time.time() - t
        if hdr_seen is not None and time.time() - last_debug > 1:
            # simpan area pesanan + teks yang terbaca, untuk dicek kalau salah
            last_debug = time.time()
            cv2.imwrite("debug_pesanan.png", img[y1:y2, x1:x2])
            with open("debug_pesanan.txt", "w", encoding="utf-8") as f:
                f.write(f"terbaca: {order}\n")
                for b in sorted(roi_boxes, key=lambda b: (b.cy, b.cx)):
                    f.write(f"{int(b.x1 - x1)},{int(b.y1 - y1)}  {b.text}\n")

        now = time.time()
        names = {n for n, _, _ in order}
        for n in list(pending):
            if n not in names:
                del pending[n]

        todo = []
        for name, done, total in order:
            need = total - done
            if need <= 0:
                continue
            p = pending.get(name)
            if p and p[0] == total and now - p[1] < args.retry:
                continue  # sudah diklik, tunggu angka di layar berubah
            if p and p[2] >= 3:
                if p[2] == 3:
                    print(f"[!] {name} sudah 3x diklik tapi belum masuk "
                          "-> kalibrasi ulang (atau stok habis)")
                    p[2] += 1
                    need_full = True
                continue
            todo.append((name, need, total))

        if todo:
            print(f"Pesanan (baca {read_time:.2f} dtk):",
                  ", ".join(f"{n} {d}/{t}" for n, d, t in order))
            for name, need, total in todo:
                key = lookup(positions, name)
                if key is None:
                    print(f"[!] '{name}' belum ditemukan di panel -> kalibrasi ulang")
                    need_full = True
                    continue
                x, y = positions[key]
                for _ in range(need):
                    if state["quit"] or state["paused"]:
                        break
                    click(rect, x, y)
                    time.sleep(args.click_delay)
                print(f"   klik {key} x{need}")
                p = pending.get(name)
                pending[name] = [total, time.time(), (p[2] + 1) if p else 1]
            continue

        # ---- tidak ada yang perlu diklik: cek dialog utang / mini-game ----
        if dialog_visible(img) and now - last_dialog_check > 0.3:
            crop, sc, off = dialog_area(img)
            if handle_dialog(run_ocr(crop, scale=sc, offset=off), rect):
                continue
            last_dialog_check = now + 1.2  # gelap tapi bukan dialog dikenal
        # [NONAKTIF] auto belanja stok -- hapus tanda # untuk mengaktifkan lagi
        # # ---- cek stok berkala (hanya saat warung sepi) ----
        # if (args.restock and note is None and not mission["step"]
        #         and time.time() - last_customer > 3
        #         and time.time() - last_stock_check > args.stok_interval):
        #     last_stock_check = time.time()
        #     boxes = run_ocr(img, scale=1.0, det=(1280, "max"))
        #     new_pos = calibrate(boxes)
        #     if len(new_pos) >= 20:
        #         positions = new_pos  # sekalian segarkan posisi barang
        #         low = sorted(n for n, v in LAST_STOCKS.items()
        #                      if n in KNOWN_ITEMS and v < args.stok_min)
        #         if low:
        #             restock(low)
        #             last_thumb, need_full = None, True
        #             continue
        # ---- Kerja Sampingan (hanya saat tidak ada pembeli) ----
        if note is not None:
            last_customer = time.time()
        # [NONAKTIF] alur misi + auto-play mini-game -- hapus tanda # untuk mengaktifkan lagi
        # if (args.misi and note is None and (mission["step"] or time.time() - last_customer > 3)
        #         and mission_scan(img, rect)):
        #     continue
        time.sleep(args.interval)
    print("Bot berhenti.")


def main():
    ap = argparse.ArgumentParser(description="Bot Warung Life Simulator")
    ap.add_argument("--test", nargs="+", metavar="GAMBAR", help="uji dari screenshot")
    ap.add_argument("--window", default="Warung", help="potongan judul jendela game")
    ap.add_argument("--dry-run", action="store_true", help="tidak benar-benar klik")
    # [DIUBAH] semua utang diterima (dulu: default=30000 -> di atas itu ditolak)
    ap.add_argument("--max-utang", type=int, default=10 ** 12,
                    help="belanja di atas ini -> utang ditolak (default: terima semua)")
    ap.add_argument("--interval", type=float, default=0.05, help="jeda cek layar (detik)")
    ap.add_argument("--click-delay", type=float, default=0.03, help="jeda antar klik")
    ap.add_argument("--retry", type=float, default=1.5,
                    help="klik ulang kalau angka pesanan belum berubah setelah sekian detik")
    ap.add_argument("--no-autoplay", dest="autoplay", action="store_false",
                    help="jangan mainkan mini-game (rengginang, angkut semen) otomatis")
    ap.add_argument("--drag-time", type=float, default=0.12, help="lama gerakan drag")
    ap.add_argument("--drag-pause", type=float, default=0.12, help="jeda antar drag")
    ap.add_argument("--no-restock", dest="restock", action="store_false",
                    help="matikan belanja stok otomatis")
    ap.add_argument("--stok-min", type=int, default=20,
                    help="belanja kalau stok di bawah angka ini (default 20)")
    ap.add_argument("--stok-tambah", type=int, default=10,
                    help="jumlah beli per barang, kelipatan 5 (default 10)")
    ap.add_argument("--min-saldo", type=int, default=500000,
                    help="uang di laci yang wajib disisakan (default 500000)")
    ap.add_argument("--stok-interval", type=float, default=90,
                    help="cek stok tiap sekian detik saat sepi (default 90)")
    ap.add_argument("--no-misi", dest="misi", action="store_false",
                    help="matikan otomatis Kerja Sampingan")
    ap.add_argument("--misi-interval", type=float, default=20,
                    help="cek misi tiap sekian detik saat warung sepi")
    args = ap.parse_args()
    if args.test:
        test_mode(args)
    else:
        live_mode(args)


if __name__ == "__main__":
    main()
