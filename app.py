"""Prototipe web: klasifikasi kerusakan permukaan kayu (normal / retak / berlubang).

Jalankan lokal:  streamlit run app.py
"""
import cv2
import streamlit as st

from pipeline import KELAS, analisis_bytes, muat_konfigurasi

BATAS_MB = 10

st.set_page_config(page_title="Deteksi Kerusakan Kayu", page_icon=None, layout="wide")


@st.cache_resource
def _konfigurasi():
    return muat_konfigurasi("konfigurasi.json")


nama_cfg, cfg, ambang = _konfigurasi()

st.title("Deteksi Kerusakan Permukaan Kayu")
st.write("Unggah foto permukaan kayu untuk diklasifikasikan sebagai **normal**, **retak**, atau **berlubang** "
         "dengan analisis tekstur (GLCM), deteksi tepi (Canny), dan segmentasi kontras lokal.")

with st.expander("Batasan sistem"):
    st.markdown(
        "- Foto close-up kayu berwarna terang, jarak sekitar 20–40 cm, tanpa objek lain di dalam bingkai.\n"
        "- Metode berbasis aturan (tanpa deep learning); hasil dapat meleset pada kayu bercat, "
        "bermata kayu, bernoda, atau dengan pantulan cahaya kuat.\n"
        "- Lubang yang sangat kecil dapat tidak terdeteksi.\n"
        "- Ambang keputusan ditentukan dari data pengembangan yang kecil, jadi hasil bersifat indikatif.\n"
        "- Foto diproses di memori dan **tidak disimpan** oleh aplikasi ini."
    )

berkas = st.file_uploader("Unggah citra (JPG/PNG)", type=["jpg", "jpeg", "png"])
acuan_pilih = st.selectbox("Label acuan (opsional, untuk memeriksa hasil)", ["(tidak diketahui)"] + KELAS)

if berkas is not None:
    data = berkas.getvalue()
    if len(data) > BATAS_MB * 1024 * 1024:
        st.error(f"Ukuran file melebihi {BATAS_MB} MB. Perkecil citra terlebih dahulu.")
    else:
        try:
            bgr, hasil = analisis_bytes(data, cfg, ambang)
        except ValueError as e:
            st.error(str(e))
        else:
            f = hasil["fitur"]
            label = hasil["label"]
            kol = st.columns(3)
            kol[0].image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), caption="Citra input", width="stretch")
            kol[1].image(hasil["antara"]["mask"], caption="Mask kerusakan", width="stretch")
            kol[2].image(hasil["antara"]["tepi"], caption="Tepi Canny", width="stretch")

            st.subheader(f"Hasil: {label.upper()}")
            if acuan_pilih != "(tidak diketahui)":
                if acuan_pilih == label:
                    st.success(f"Sesuai dengan acuan ({acuan_pilih}).")
                else:
                    st.warning(f"Tidak sesuai: acuan {acuan_pilih}, hasil {label}.")
            m = st.columns(4)
            m[0].metric("Waktu komputasi", f"{hasil['waktu'] * 1000:.0f} ms")
            m[1].metric("Luas kerusakan (komponen)", f"{f['luas_komponen']:.2%}")
            m[2].metric("Dominansi lubang", f"{f['dominansi_lubang']:.3f}")
            m[3].metric("Jumlah komponen", f["n_komponen"])

            with st.expander("Detail fitur dan ambang"):
                st.write(f"Konfigurasi: **{nama_cfg}** | ambang: T_RUSAK = {ambang['T_RUSAK']}, "
                         f"T_LUBANG = {ambang['T_LUBANG']}")
                st.table({
                    "fitur": ["luas mask", "luas komponen", "dominansi lubang", "kepadatan tepi",
                              "GLCM kontras", "GLCM homogenitas", "GLCM energi", "GLCM korelasi"],
                    "nilai": [f"{f['luas_kerusakan']:.4f}", f"{f['luas_komponen']:.4f}",
                              f"{f['dominansi_lubang']:.3f}", f"{f['kepadatan_tepi']:.4f}",
                              f"{f['kontras']:.3f}", f"{f['homogenitas']:.3f}",
                              f"{f['energi']:.3f}", f"{f['korelasi']:.3f}"],
                })
                st.caption("Aturan: luas komponen < T_RUSAK → normal; dominansi lubang ≥ T_LUBANG → berlubang; "
                           "selain itu → retak. Kepadatan tepi dan GLCM ditampilkan sebagai fitur pendukung.")
else:
    st.info("Belum ada citra. Unggah foto kayu untuk memulai.")
