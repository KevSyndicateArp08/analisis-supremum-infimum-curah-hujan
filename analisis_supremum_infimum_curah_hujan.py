import numpy as np
import pandas as pd

# ==============================================================================
# 1. DATA CURAH HUJAN BULANAN BMKG (JANUARI 2025 - OKTOBER 2026) - TABEL 2
# ==============================================================================
bulan = [
    "Jan 2025", "Feb 2025", "Mar 2025", "Apr 2025", "Mei 2025", "Jun 2025",
    "Jul 2025", "Agu 2025", "Sep 2025", "Okt 2025", "Nov 2025", "Des 2025",
    "Jan 2026", "Feb 2026", "Mar 2026", "Apr 2026", "Mei 2026", "Jun 2026",
    "Jul 2026", "Agu 2026", "Sep 2026", "Okt 2026"
]

# Stasiun 96041 (BBMKG Wilayah I) & Stasiun 96033 (Stamar Belawan) dalam mm
stasiun_96041 = [
    390.3, 236.8, 119.4, 201.8, 266.9, 193.0, 191.7, 356.5, 267.1, 418.0, 541.8, 273.1,
    191.8, 154.5, 140.1, 194.2, 209.8, 420.5, 429.3, 175.0, 367.9, 161.1
]

stasiun_96033 = [
    300.5,  26.6,  94.0, 267.2, 100.9, 247.8, 157.6, 212.4, 316.5, 389.9, 662.4, 211.8,
     63.8,  59.6, 127.6, 111.6, 156.6, 155.6,  71.8, 115.4, 208.0, 168.8
]

df = pd.DataFrame({
    "i": range(1, len(bulan) + 1),
    "Bulan": bulan,
    "Stasiun_96041": stasiun_96041,
    "Stasiun_96033": stasiun_96033
})

# ==============================================================================
# 2. PEMERIKSAAN DATA & PEMBENTUKAN HIMPUNAN (SUBBAB 3.3 & 3.4)
# ==============================================================================
# Hapus kode khusus BMKG (8888: tidak terukur, 9999: tidak ada pengukuran) jika ada
df_bersih = df.replace([8888, 9999], np.nan).dropna()
assert len(df_bersih) == 22, "Jumlah data harus 22 bulan per stasiun!"

df_bersih["d_i"] = df_bersih["Stasiun_96041"] - df_bersih["Stasiun_96033"]

# Pembentukan himpunan bagian bilangan real R (menggunakan set sesuai definisi)
A = set(df_bersih["Stasiun_96041"])
B = set(df_bersih["Stasiun_96033"])
D = set(df_bersih["d_i"])

assert len(A) > 0 and len(B) > 0, "Himpunan A dan B tidak boleh kosong!"

# ==============================================================================
# 3. PENENTUAN & VERIFIKASI SUPREMUM - INFIMUM (DEFINISI 1, TEOREMA 1 & 2)
# ==============================================================================
def analisis_sup_inf(H, nama_himpunan):
    """Menghitung dan memverifikasi sup dan inf secara deduktif pada himpunan berhingga."""
    u = max(H)  # Teorema 2: sup H = max H untuk H berhingga tak kosong
    l = min(H)  # Teorema 2: inf H = min H untuk H berhingga tak kosong

    # Verifikasi 1: Definisi 1 & 2 (u batas atas, l batas bawah)
    assert all(x <= u for x in H), f"Gagal batas atas pada {nama_himpunan}"
    assert all(l <= x for x in H), f"Gagal batas bawah pada {nama_himpunan}"

    # Verifikasi 2: Teorema 1 (Karakterisasi epsilon)
    for eps in [1e-6, 1e-3, 0.1, 1.0]:
        assert any(s > u - eps for s in H), f"Gagal karakterisasi eps sup pada {nama_himpunan}"
        assert any(s < l + eps for s in H), f"Gagal karakterisasi eps inf pada {nama_himpunan}"

    # Verifikasi 3: Ukuran ketajaman (jarak ke anggota terdekat berikutnya)
    urut = sorted(H)
    jarak_sup = urut[-1] - urut[-2]
    jarak_inf = urut[1] - urut[0]

    return {
        "sup": u,
        "inf": l,
        "rentang": u - l,
        "titik_tengah": (u + l) / 2,
        "kedua_tertinggi": urut[-2],
        "jarak_sup": jarak_sup,
        "kedua_terendah": urut[1],
        "jarak_inf": jarak_inf
    }

res_A = analisis_sup_inf(A, "A (Stasiun 96041)")
res_B = analisis_sup_inf(B, "B (Stasiun 96033)")

# ==============================================================================
# 4. PERBANDINGAN ANTARSTASIUN & UJI KONSISTENSI (PROPOSISI 1, 2, DAN 3)
# ==============================================================================
delta_sup = abs(res_A["sup"] - res_B["sup"])
delta_inf = abs(res_A["inf"] - res_B["inf"])

# Proposisi 1(b): Gabungan himpunan
sup_gabungan = max(A | B)
inf_gabungan = min(A | B)
assert sup_gabungan == max(res_A["sup"], res_B["sup"])
assert inf_gabungan == min(res_A["inf"], res_B["inf"])

# Proposisi 2: Kestabilan terhadap selisih berpasangan
sup_D = max(D)
inf_D = min(D)
delta = max(abs(d) for d in df_bersih["d_i"])
assert delta_sup <= delta and delta_inf <= delta, "Gagal verifikasi Proposisi 2!"

# Proposisi 3: Jarak Hausdorff d_H(A, B)
arah_A_ke_B = max(min(abs(a - b) for b in B) for a in A)
arah_B_ke_A = max(min(abs(b - a) for a in A) for b in B)
d_H = max(arah_A_ke_B, arah_B_ke_A)
assert d_H >= delta_sup and d_H >= delta_inf, "Gagal verifikasi Proposisi 3!"

# ==============================================================================
# 5. ANALISIS SUB-HIMPUNAN PER TAHUN (PROPOSISI 1a)
# ==============================================================================
A_2025 = set(df_bersih.iloc[:12]["Stasiun_96041"])
A_2026 = set(df_bersih.iloc[12:]["Stasiun_96041"])
B_2025 = set(df_bersih.iloc[:12]["Stasiun_96033"])
B_2026 = set(df_bersih.iloc[12:]["Stasiun_96033"])

# Verifikasi Proposisi 1(a): Monotonisitas himpunan bagian
assert max(A_2026) <= res_A["sup"] and res_A["inf"] <= min(A_2026)
assert max(B_2026) <= res_B["sup"] and res_B["inf"] <= min(B_2026)

# Irisan setara Jan-Okt (10 bulan)
A_2025_jan_okt = set(df_bersih.iloc[:10]["Stasiun_96041"])
B_2025_jan_okt = set(df_bersih.iloc[:10]["Stasiun_96033"])

# ==============================================================================
# 6. STATISTIK PENDUKUNG & KLASIFIKASI KRITERIA BMKG (TABEL 6 & 7)
# ==============================================================================
def statistik_deskriptif(series):
    mean = series.mean()
    std = series.std(ddof=1)  # Simpangan baku sampel
    cv = (std / mean) * 100
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    return {
        "Rata-rata (mm)": round(mean, 2),
        "Median (mm)": round(series.median(), 2),
        "Kuartil 1 - Kuartil 3 (mm)": f"{q1:.2f} - {q3:.2f}",
        "Simpangan baku sampel (mm)": round(std, 2),
        "Koefisien variasi (%)": f"{cv:.1f}%",
        "Jumlah 22 bulan (mm)": round(series.sum(), 1)
    }

def klasifikasi_bmkg(series):
    return {
        "Rendah (< 100 mm)": int((series < 100).sum()),
        "Menengah (100-300 mm)": int(((series >= 100) & (series <= 300)).sum()),
        "Tinggi (300-500 mm)": int(((series > 300) & (series <= 500)).sum()),
        "Sangat tinggi (> 500 mm)": int((series > 500).sum())
    }

# ==============================================================================
# 7. CETAK SELURUH OUTPUT TABEL & VERIFIKASI
# ==============================================================================
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

print("=== TABEL 2: DATA CURAH HUJAN BULANAN (mm) ===")
print(df_bersih.to_string(index=False))

print("\n=== TABEL 3: SUPREMUM, INFIMUM, DAN KETAJAMAN EKSTREM ===")
tabel_3 = pd.DataFrame({
    "Ukuran": [
        "sup (= max)", "inf (= min)", "Rentang R", "Titik tengah interval",
        "Nilai tertinggi ke-2", "Jarak sup ke anggota terdekat",
        "Nilai terendah ke-2", "Jarak inf ke anggota terdekat"
    ],
    "Stasiun 96041 (A)": [
        f"{res_A['sup']:.1f} mm", f"{res_A['inf']:.1f} mm",
        f"{res_A['rentang']:.1f} mm", f"{res_A['titik_tengah']:.1f} mm",
        f"{res_A['kedua_tertinggi']:.1f} mm", f"{res_A['jarak_sup']:.1f} mm",
        f"{res_A['kedua_terendah']:.1f} mm", f"{res_A['jarak_inf']:.1f} mm"
    ],
    "Stasiun 96033 (B)": [
        f"{res_B['sup']:.1f} mm", f"{res_B['inf']:.1f} mm",
        f"{res_B['rentang']:.1f} mm", f"{res_B['titik_tengah']:.1f} mm",
        f"{res_B['kedua_tertinggi']:.1f} mm", f"{res_B['jarak_sup']:.1f} mm",
        f"{res_B['kedua_terendah']:.1f} mm", f"{res_B['jarak_inf']:.1f} mm"
    ]
})
print(tabel_3.to_string(index=False))

print("\n=== TABEL 4: PERBANDINGAN ANTARSTASIUN ===")
tabel_4 = pd.DataFrame({
    "Ukuran": [
        "Delta sup = |sup A - sup B|",
        "Delta inf = |inf A - inf B|",
        "Rasio rentang (RB / RA)",
        "sup (A U B)",
        "inf (A U B)",
        "sup A / sup B",
        "inf A / inf B"
    ],
    "Nilai": [
        f"{delta_sup:.1f} mm",
        f"{delta_inf:.1f} mm",
        f"{res_B['rentang'] / res_A['rentang']:.2f}",
        f"{sup_gabungan:.1f} mm",
        f"{inf_gabungan:.1f} mm",
        f"{res_A['sup'] / res_B['sup']:.2f}",
        f"{res_A['inf'] / res_B['inf']:.2f}"
    ]
})
print(tabel_4.to_string(index=False))

print("\n=== SUBBAB 4.4: PEMERIKSAAN KONSISTENSI (PROPOSISI 2 & 3) ===")
print(f"sup D = {sup_D:.1f} mm | inf D = {inf_D:.1f} mm | delta = max|d_i| = {delta:.1f} mm")
print(f"Jarak berarah A -> B = {arah_A_ke_B:.1f} mm | B -> A = {arah_B_ke_A:.1f} mm")
print(f"Jarak Hausdorff d_H(A, B) = {d_H:.1f} mm")
print(f"Batas teoretis selisih: [{res_A['inf'] - res_B['sup']:.1f}, {res_A['sup'] - res_B['inf']:.1f}] mm")
print(f"Bulan dengan x_i > y_i: {(df_bersih['d_i'] > 0).sum()} dari 22 bulan (rata-rata d_i = {df_bersih['d_i'].mean():.1f} mm)")

print("\n=== TABEL 5: SUPREMUM DAN INFIMUM PER TAHUN ===")
tabel_5 = pd.DataFrame({
    "Himpunan": ["A (seluruhnya)", "A_2025", "A_2026", "B (seluruhnya)", "B_2025", "B_2026"],
    "Banyak data": [len(A), len(A_2025), len(A_2026), len(B), len(B_2025), len(B_2026)],
    "sup (mm)": [max(A), max(A_2025), max(A_2026), max(B), max(B_2025), max(B_2026)],
    "inf (mm)": [min(A), min(A_2025), min(A_2026), min(B), min(B_2025), min(B_2026)]
})
print(tabel_5.to_string(index=False))
print(f"Irisan Jan-Okt 2025 -> A: sup={max(A_2025_jan_okt):.1f}, inf={min(A_2025_jan_okt):.1f} | B: sup={max(B_2025_jan_okt):.1f}, inf={min(B_2025_jan_okt):.1f}")

print("\n=== TABEL 6: STATISTIK DESKRIPTIF PENDUKUNG ===")
stat_96041 = statistik_deskriptif(df_bersih["Stasiun_96041"])
stat_96033 = statistik_deskriptif(df_bersih["Stasiun_96033"])
tabel_6 = pd.DataFrame({
    "Statistik": list(stat_96041.keys()),
    "Stasiun 96041": list(stat_96041.values()),
    "Stasiun 96033": list(stat_96033.values())
})
print(tabel_6.to_string(index=False))

print("\n=== TABEL 7: KLASIFIKASI CURAH HUJAN KRITERIA BMKG ===")
klas_96041 = klasifikasi_bmkg(df_bersih["Stasiun_96041"])
klas_96033 = klasifikasi_bmkg(df_bersih["Stasiun_96033"])
tabel_7 = pd.DataFrame({
    "Kategori": list(klas_96041.keys()),
    "Stasiun 96041": list(klas_96041.values()),
    "Stasiun 96033": list(klas_96033.values())
})
print(tabel_7.to_string(index=False))
print("\n[OK] Seluruh verifikasi definisi, teorema, dan proposisi berhasil dilewati tanpa galat.")