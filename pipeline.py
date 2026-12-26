"""Pipeline klasifikasi kerusakan permukaan kayu (normal / retak / berlubang).

Disalin dari Notebook V3 (konfigurasi terpilih). Tidak ada kalibrasi di sini:
parameter dan ambang dibaca dari konfigurasi.json.
"""
import json
import math
import time

import cv2
import numpy as np

KELAS = ["normal", "retak", "berlubang"]
BATAS_PIKSEL = 40_000_000        # tolak citra yang terlalu besar (perlindungan memori)

_OFFSET = {0: (0, 1), 45: (-1, 1), 90: (1, 0), 135: (1, 1)}   # (dy, dx) per sudut, dikali jarak


# ---------------------------------------------------------------- konfigurasi
def _ke_tuple(nilai):
    return tuple(nilai) if isinstance(nilai, list) else nilai


def muat_konfigurasi(path="konfigurasi.json"):
    """Baca konfigurasi.json. Mengembalikan (nama, cfg, ambang)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    cfg = {tahap: {k: _ke_tuple(v) for k, v in params.items()}
           for tahap, params in data["konfigurasi"].items()}
    return data["nama_konfigurasi"], cfg, data["ambang"]


# ------------------------------------------------------------------ input
def baca_citra(data_bytes):
    """Decode byte file (jpg/png) menjadi citra BGR. Melempar ValueError bila gagal."""
    if not data_bytes:
        raise ValueError("File kosong.")
    bgr = cv2.imdecode(np.frombuffer(data_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Gagal membaca citra. Gunakan file JPG atau PNG yang valid.")
    h, w = bgr.shape[:2]
    if h * w > BATAS_PIKSEL:
        raise ValueError(f"Citra terlalu besar ({w}x{h}). Perkecil terlebih dahulu.")
    return bgr


# --------------------------------------------------------------- tahap-tahap
def preprocessing(bgr, p):
    if p.get("lebar_tetap"):                       # normalisasi resolusi (jaga rasio aspek)
        h, w = bgr.shape[:2]
        interp = cv2.INTER_AREA if w > p["lebar_tetap"] else cv2.INTER_LINEAR
        bgr = cv2.resize(bgr, (p["lebar_tetap"], max(1, round(h * p["lebar_tetap"] / w))),
                         interpolation=interp)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if p["clahe"]:
        g = cv2.createCLAHE(clipLimit=p["clip"], tileGridSize=p["tile"]).apply(g)
    if p["gauss"]:
        g = cv2.GaussianBlur(g, p["gauss"], 0)
    return g


def segmentasi(g, s):
    if s["metode"] == "otsu":
        _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return m
    if s["metode"] == "lokal":
        lok = cv2.GaussianBlur(g.astype(np.float32), (s["jendela"], s["jendela"]), 0)
        return (((lok - g.astype(np.float32)) > s["delta"]).astype(np.uint8)) * 255
    raise ValueError("metode segmentasi tidak dikenal: " + s["metode"])


def ekstraksi_tepi(g, t):
    tepi = cv2.Canny(g, t["lo"], t["hi"])
    return tepi, float(np.count_nonzero(tepi)) / tepi.size


def ekstraksi_tekstur(g, t):
    L = t["levels"]
    q = (g.astype(np.int32) * L) // 256
    h, w = q.shape
    glcm = np.zeros((L, L), dtype=np.float64)
    for sdt in t["sudut"]:
        dy, dx = (v * t["jarak"] for v in _OFFSET[sdt])
        a = q[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
        b = q[max(0, dy):h - max(0, -dy), max(0, dx):w - max(0, -dx)]
        glcm += np.bincount((a * L + b).ravel(), minlength=L * L).reshape(L, L)
    p = glcm / glcm.sum()
    I, J = np.indices((L, L))
    mu_i, mu_j = (p * I).sum(), (p * J).sum()
    sd_i = math.sqrt(max((p * (I - mu_i) ** 2).sum(), 1e-9))
    sd_j = math.sqrt(max((p * (J - mu_j) ** 2).sum(), 1e-9))
    return {
        "kontras": float((p * (I - J) ** 2).sum()),
        "homogenitas": float((p / (1 + np.abs(I - J))).sum()),
        "energi": float((p ** 2).sum()),
        "korelasi": float(((I - mu_i) * (J - mu_j) * p).sum() / (sd_i * sd_j)),
    }


def ekstraksi_bentuk(mask, b):
    h, w = mask.shape
    total = h * w
    luas_min = max(b["luas_min_rel"] * total, b["luas_min_px"])   # relatif terhadap ukuran citra
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    lubang = retak = lubang_maks = 0.0
    komponen = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < luas_min:
            continue
        fill = area / max(bw * bh, 1)
        rasio = max(bw, bh) / max(min(bw, bh), 1)
        if rasio < b["rasio_bulat_maks"] and fill >= b["fill_min"]:
            lubang += area
            lubang_maks = max(lubang_maks, area)
            jenis = "lubang"
        else:
            retak += area
            jenis = "retak"
        komponen.append((int(x), int(y), int(bw), int(bh), jenis))
    luas_komp = (lubang + retak) / total
    fitur = {
        "luas_kerusakan": float(np.count_nonzero(mask)) / total,
        "rasio_lubang": lubang / total,
        "rasio_retak": retak / total,
        "luas_komponen": luas_komp,
        "lubang_maks": lubang_maks / total,
        "dominansi_lubang": (lubang_maks / total) / luas_komp if luas_komp > 0 else 0.0,
        "n_komponen": len(komponen),
    }
    return fitur, komponen


def pengambilan_keputusan(f, ambang):
    if f["luas_komponen"] < ambang["T_RUSAK"]:
        return "normal"
    if f["dominansi_lubang"] >= ambang["T_LUBANG"]:
        return "berlubang"
    return "retak"


# ------------------------------------------------------------------ pipeline
def pipeline(bgr, cfg, ambang):
    t0 = time.perf_counter()
    g = preprocessing(bgr, cfg["preprocessing"])
    mask = segmentasi(g, cfg["segmentasi"])
    tepi, kepadatan_tepi = ekstraksi_tepi(g, cfg["tepi"])
    tekstur = ekstraksi_tekstur(g, cfg["tekstur"])
    bentuk, komponen = ekstraksi_bentuk(mask, cfg["bentuk"])
    fitur = {**bentuk, "kepadatan_tepi": kepadatan_tepi, **tekstur}
    label = pengambilan_keputusan(fitur, ambang)
    return {"label": label, "fitur": fitur, "waktu": time.perf_counter() - t0,
            "antara": {"gray": g, "mask": mask, "tepi": tepi, "komponen": komponen}}


def analisis_bytes(data_bytes, cfg, ambang):
    """Dari byte file ke hasil pipeline. Mengembalikan (citra_bgr, hasil)."""
    bgr = baca_citra(data_bytes)
    return bgr, pipeline(bgr, cfg, ambang)
