# analisis-supremum-infimum-curah-hujan
Kode Python untuk analisis supremum, infimum, dan jarak Hausdorff pada data curah hujan bulanan BMKG.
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
