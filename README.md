# Warung Life Simulator Bot 🛒🤖

Bot auto-klik untuk game **Warung Life Simulator** di Windows, ditulis dengan Python.
Bot membaca kertas **PESANAN** pembeli memakai OCR, lalu mengklik barang yang diminta di rak, otomatis.

*An auto-click bot for **Warung Life Simulator** on Windows, written in Python. It reads each customer's **PESANAN** (order) note with OCR and clicks the requested items on the shelf. English below.*

> Proyek penggemar, tidak resmi, dan tidak berafiliasi dengan developer game. / *Unofficial fan project, not affiliated with the game's developer.*

---

## 🇮🇩 Bahasa Indonesia

### Isi repo

| File | Untuk siapa | Fitur |
|---|---|---|
| `bot_warung.py` | Versi lengkap (yang tampil di video) | Layani pesanan, jawab dialog minta ngutang, tolak ajakan mini-game, hotkey pause/stop, mode uji dari screenshot |
| `bot_sederhana.py` | Versi belajar (±200 baris) | Layani pesanan, jawab dialog minta ngutang, tolak ajakan mini-game |

### Cara kerja

1. **Screenshot** jendela game (`mss`).
2. **OCR** membaca teks di layar (`rapidocr_onnxruntime`): label nama barang di rak dan kertas PESANAN, misalnya `Permen 0/1`.
3. **Kalibrasi**: posisi tiap barang dicari dari label namanya, jadi tetap jalan walau tata letak rak berubah.
4. **Klik** barang sejumlah yang kurang (`pyautogui`).

Contoh log asli saat bot jalan:

```
Kalibrasi (3.3 dtk): 38 barang
Pesanan (baca 0.28 dtk): Permen 0/1
   klik Permen x1
Pesanan (baca 0.25 dtk): Buku tulis 0/1, Soda 0/1
   klik Buku tulis x1
   klik Soda x1
```

### Kebutuhan

- Windows
- Python 3 (centang **"Add Python to PATH"** saat install)
- Game Warung Life Simulator berjalan dalam mode jendela (windowed)

### Instalasi

```bash
git clone https://github.com/Berykwn/warung-lifr-simluator-mod.git
cd warung-lifr-simluator-mod
pip install -r requirements.txt
```

### Cara pakai

**Versi lengkap**

```bash
python bot_warung.py                     # jalankan bot
python bot_warung.py --dry-run           # hanya membaca & menampilkan, TIDAK mengklik
python bot_warung.py --test gambar.png   # uji dari screenshot, tanpa game
python bot_warung.py --window "Warung Life Simulator"   # tentukan judul jendela game
python bot_warung.py --max-utang 30000   # tolak utang di atas Rp30.000 (bawaan: terima semua)
```

- `F8` = pause / lanjut, `F9` = berhenti
- Darurat: gerakkan mouse ke **pojok kiri-atas** layar (failsafe pyautogui)
- Lihat semua opsi: `python bot_warung.py --help`

**Versi sederhana**

```bash
python bot_sederhana.py --uji   # hanya membaca, tidak mengklik
python bot_sederhana.py         # jalan beneran
```

Berhenti dengan `Ctrl+C` atau mouse ke pojok kiri-atas. Pengaturan (`JUDUL_JENDELA`, `TERIMA_UTANG`, `JEDA_KLIK`) ada di bagian atas file.

### Tips & catatan

- **Judul jendela.** Pencarian judul `Warung` bisa ikut cocok dengan jendela lain, misalnya File Explorer yang membuka folder `warung-life-simulator-mod`. Pakai judul yang lebih spesifik: `--window "Warung Life Simulator"`.
- **Bot hanya bekerja saat jendela game ada di depan**, supaya tidak mengklik aplikasi lain.
- **Fitur yang sedang dimatikan di `bot_warung.py`:** auto belanja stok, alur Kerja Sampingan, dan auto-play mini-game. Kodenya ada, tapi diberi tanda `#`. Hapus tanda `#` di bagian bertanda `[NONAKTIF]` untuk mencoba.
- **Mini-game dengan papan peringkat** ("JUARA MINGGU INI") sengaja tidak dimainkan otomatis. Bot membuat file `stop_autoplay_*.txt` dan berhenti memainkannya.
- File `debug_*.png` dan `debug_*.txt` berisi screenshot layar Anda, jadi sudah dikecualikan lewat `.gitignore`.
- Update game bisa membuat bot perlu disesuaikan, misalnya nama barang baru di daftar `KNOWN_ITEMS` / `BARANG`.

### Disclaimer

Gunakan dengan bijak dan risiko ditanggung sendiri. Ikuti ketentuan game. Proyek ini untuk belajar otomasi & computer vision.

---

## 🇬🇧 English

### What's inside

| File | For | Features |
|---|---|---|
| `bot_warung.py` | Full version (the one in the video) | Serves orders, answers "minta ngutang" (credit request) dialogs, dismisses mini-game invites, pause/stop hotkeys, screenshot test mode |
| `bot_sederhana.py` | Learning version (~200 lines) | Serves orders, answers credit dialogs, dismisses mini-game invites |

### How it works

1. **Capture** the game window (`mss`).
2. **OCR** the screen (`rapidocr_onnxruntime`): shelf item labels and the PESANAN note, e.g. `Permen 0/1`.
3. **Calibrate** each item's click point from its label, so it keeps working when the shelf layout changes.
4. **Click** the item as many times as still needed (`pyautogui`).

### Requirements

- Windows
- Python 3 (tick **"Add Python to PATH"** when installing)
- Warung Life Simulator running in windowed mode

### Install

```bash
git clone https://github.com/Berykwn/warung-lifr-simluator-mod.git
cd warung-lifr-simluator-mod
pip install -r requirements.txt
```

### Usage

```bash
python bot_warung.py                     # run the bot
python bot_warung.py --dry-run           # read & print only, no clicks
python bot_warung.py --test image.png    # test on a screenshot, no game needed
python bot_warung.py --window "Warung Life Simulator"   # set the game window title
python bot_warung.py --max-utang 30000   # refuse credit above Rp30,000 (default: accept all)

python bot_sederhana.py --uji            # simple version, read only
python bot_sederhana.py                  # simple version, for real
```

- `F8` pause/resume, `F9` stop (full version); `Ctrl+C` (simple version)
- Emergency stop: move the mouse to the **top-left corner** of the screen

### Notes

- The default title match `Warung` can also hit other windows (e.g. a File Explorer window on this folder). Use `--window "Warung Life Simulator"`.
- The bot only acts while the game window is in front.
- Auto-restock, side missions and mini-game autoplay are present in `bot_warung.py` but commented out (`[NONAKTIF]`).
- Mini-games with a leaderboard are deliberately not auto-played.
- `debug_*` files contain screenshots of your screen and are git-ignored.

### Disclaimer

Use responsibly and at your own risk, and follow the game's terms. Built for learning automation and computer vision.

## License

[MIT](LICENSE)
