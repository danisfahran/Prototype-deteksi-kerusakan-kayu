# Deteksi Kerusakan Permukaan Kayu
Anggota Kelompok
Arsyadillah Fahran Daniswara (24.0504.0009)
Muhammad Wildan Ashidiqi (24.0504.0010)

Prototipe web untuk mengklasifikasikan foto permukaan kayu menjadi **normal**, **retak**, atau **berlubang** dengan analisis tekstur (GLCM), deteksi tepi (Canny), dan segmentasi kontras lokal. Metode berbasis aturan, tanpa deep learning.

Proyek final mata kuliah Pengolahan Citra Digital.

**Demo online:** _https://prototype-deteksi-kerusakan-kayu-5gnkvbwdnw4sqh8sgwlhga.streamlit.app/_

## Fitur

- Unggah foto JPG/PNG (maksimal 10 MB).
- Menampilkan citra input, mask kerusakan, dan peta tepi Canny.
- Menampilkan label hasil, waktu komputasi, luas komponen kerusakan, dominansi lubang, dan fitur GLCM.
- Label acuan opsional untuk memeriksa apakah hasil sesuai.
- Foto diproses di memori dan tidak disimpan oleh aplikasi.

## Struktur proyek

| File | Isi |
|---|---|
| `app.py` | Antarmuka Streamlit |
| `pipeline.py` | Tahap-tahap pengolahan citra dan aturan keputusan |
| `konfigurasi.json` | Parameter konfigurasi terpilih (K3) dan ambang keputusan |
| `requirements.txt` | Dependensi Python |

## Menjalankan secara lokal

Membutuhkan Python 3.9 atau lebih baru.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di `http://localhost:8501`.

## Cara kerja

```
citra → preprocessing → segmentasi → fitur (bentuk, tepi, tekstur) → aturan keputusan → label
```

1. **Preprocessing:** normalisasi lebar citra ke 800 px, grayscale, CLAHE (clip 2.0, tile 8×8), dan Gaussian blur 5×5.
2. **Segmentasi:** kontras lokal. Piksel dianggap kerusakan jika lebih gelap dari rata-rata lokal (jendela 151 px) dengan selisih lebih dari 45.
3. **Fitur bentuk:** komponen terhubung pada mask yang lolos filter ukuran (minimal 0,04% luas citra) dibagi menjadi komponen membulat (lubang) dan memanjang (retak).
4. **Fitur tepi dan tekstur:** kepadatan tepi Canny (50, 150) dan fitur GLCM (kontras, homogenitas, energi, korelasi). Keduanya ditampilkan sebagai fitur pendukung dan tidak dipakai dalam aturan keputusan.
5. **Aturan keputusan:**
   - `luas_komponen < T_RUSAK` → **normal**
   - `dominansi_lubang >= T_LUBANG` → **berlubang**
   - selain itu → **retak**

Ambang `T_RUSAK` dan `T_LUBANG` dikalibrasi otomatis dari data pengembangan (10 citra) dan disimpan di `konfigurasi.json`. Aplikasi tidak melakukan kalibrasi ulang.

## Hasil eksperimen (ringkas)

| Konfigurasi | Akurasi pengembangan (10 citra) |
|---|---|
| K1: Otsu global | 50% |
| K2: CLAHE + kontras lokal (jendela 51) | 80% |
| **K3: K2 + normalisasi lebar 800 px + jendela 151** | **90%** |

Pada 5 citra uji, K3 mencapai 4/5 (80%) dengan waktu rata-rata sekitar 84 ms per citra. Karena datanya kecil, angka ini bersifat indikatif.

## Batasan

- Foto close-up kayu berwarna terang, jarak sekitar 20–40 cm, tanpa objek lain dalam bingkai.
- Hasil dapat meleset pada kayu bercat, bermata kayu, bernoda, atau dengan pantulan cahaya kuat.
- Lubang yang sangat kecil dapat tidak terdeteksi; lubang yang sangat besar dapat menghasilkan mask berbentuk cincin.
- Ambang ditentukan dari data pengembangan yang kecil (3 citra retak dan 3 citra berlubang), sehingga rentan terhadap data baru.
- Prototipe ini untuk keperluan akademik, bukan untuk inspeksi kualitas produksi.
