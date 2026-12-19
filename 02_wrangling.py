#!/usr/bin/env python3
import json
import re
import numpy as np
import pandas as pd
from haoxing_common import *

RAW, CLEAN, ML, REP = ROOT / "raw", ROOT / "clean", ROOT / "ml", ROOT / "reports"
for d in (CLEAN, ML, REP):
    d.mkdir(exist_ok=True)

def blank(x):
    return pd.isna(x) or str(x).strip() == "" or str(x).strip().lower() in ("nan", "nat", "none")

def isblank(s):
    return s.map(blank)

def parse_date(x):
    if blank(x):
        return pd.NaT
    s = str(x).strip()
    try:
        m = re.match(r"^(\d{4})-(\d{2})-(\d{2})", s)
        if m:
            return pd.Timestamp(int(m[1]), int(m[2]), int(m[3]))
        m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
        if m:
            return pd.Timestamp(int(m[3]), int(m[2]), int(m[1]))
    except ValueError:
        pass
    return pd.NaT

def parse_money(x):
    if blank(x):
        return pd.NA
    s = re.sub(r"(?i)rp", "", str(x)).strip()
    s = re.sub(r",\d{1,2}$", "", s)
    s = s.replace(".", "").replace(",", "").replace(" ", "")
    try:
        return int(s)
    except ValueError:
        return pd.NA

def parse_num(x):
    if blank(x):
        return np.nan
    try:
        return float(str(x).strip().replace(",", "."))
    except ValueError:
        return np.nan

def parse_bool(x):
    return {"true": True, "false": False}.get(str(x).strip().lower(), pd.NA)

def norm_phone(x):
    if blank(x):
        return pd.NA
    d = re.sub(r"\D", "", str(x))
    d = d if d.startswith("62") else "62" + d[1:] if d.startswith("0") else "62" + d if d.startswith("8") else ""
    return d if 10 <= len(d) <= 14 else pd.NA

def norm_name(x):
    return pd.NA if blank(x) else " ".join(str(x).split()).title()

def mapper(table):
    flat = {v: k for k, vs in table.items() for v in vs + [k]}
    return lambda x: flat.get(str(x).strip().lower(), pd.NA) if not blank(x) else pd.NA

map_status = mapper({"calon": ["prospek"], "terdaftar": ["daftar", "registered"], "aktif": ["active"],
                     "selesai": ["lulus"], "batal": ["cancel", "dibatalkan"]})
map_mode = mapper({"online": ["daring"], "offline": ["tatap muka", "luring"]})
map_method = mapper({"tunai": ["cash"], "transfer": ["tf", "transfer bank"], "qris": []})
map_tipe = mapper({"masuk": ["in"], "keluar": ["out"]})
map_sent = mapper({"positif": ["pos"], "negatif": ["neg"]})

def map_cat(x):
    s = str(x).strip().lower().replace(" ", "_")
    return s if s in EXPENSE_CATS + [INCOME_CAT] else pd.NA

def map_shuo(x):
    if blank(x):
        return pd.NA
    m = re.match(r"^shuo\s*([1-5])$", str(x).strip().lower())
    return f"Shuo {m[1]}" if m else pd.NA

log, quar, assess = [], [], []

def LG(tahap, tabel, langkah, aturan, terdampak, dibuang=0):
    log.append(dict(tahap=tahap, tabel=tabel, langkah=langkah, aturan=aturan, baris_terdampak=int(terdampak), baris_dibuang=int(dibuang)))

def A(tabel, kolom, jenis, n, contoh=""):
    if n:
        assess.append(dict(tabel=tabel, kolom=kolom, jenis_masalah=jenis, jumlah=int(n), contoh=str(contoh)[:60]))

def drop(df, mask, tabel, langkah, aturan, key, quarantine=False):
    mask = pd.Series(mask, index=df.index).fillna(False).astype(bool)
    if quarantine:
        for _, r in df[mask].iterrows():
            quar.append(dict(tabel=tabel, id=r[key], alasan=langkah, data=json.dumps({k: str(v) for k, v in r.items()}, ensure_ascii=False)))
    LG("pembersihan", tabel, langkah, aturan, mask.sum(), mask.sum())
    return df[~mask].copy()

def fix(tabel, langkah, aturan, n):
    if n:
        LG("pembersihan", tabel, langkah, aturan, n)

R = {t: pd.read_csv(RAW / f"{t}_raw.csv", dtype=str, keep_default_na=False) for t in INPUT_TABLES}
RAWN = {t: len(df) for t, df in R.items()}
LG("pengumpulan", "(semua)", "Muat raw/*.csv", "Semua kolom dibaca sebagai teks agar format asli tidak hilang", sum(RAWN.values()))

st, asm, py, lg, cl, rv, rg = (R[k] for k in ["students", "assessments", "payments", "ledger", "classes", "reviews", "registrations"])
for t, df in R.items():
    for c, _, wajib, *_ in SCHEMA[t]:
        if wajib == "Y" and c in df and c != "label_data":
            A(t, c, "nilai wajib kosong", isblank(df[c]).sum())
age = pd.to_numeric(st.usia, errors="coerce")
A("students", "usia", "di luar rentang 10-80", ((age < 10) | (age > 80)).sum(), age[(age < 10) | (age > 80)].head(1).tolist())
for c, w in RUBRIC:
    v = asm[c].map(parse_num)
    A("assessments", c, "skor di luar 0-100", ((v < 0) | (v > 100)).sum(), v[(v < 0) | (v > 100)].head(1).tolist())
    A("assessments", c, "kosong", isblank(asm[c]).sum())
    A("assessments", c, "desimal pakai koma", asm[c].str.contains(",", regex=False).sum(), "75,5")
isod = lambda s: s.str.match(r"^\d{4}-\d{2}-\d{2}$")
for t, c in [("students", "tanggal_daftar_pertama"), ("registrations", "tanggal_daftar"), ("assessments", "tanggal"),
             ("payments", "tanggal_bayar"), ("ledger", "tanggal")]:
    A(t, c, "format tanggal bukan YYYY-MM-DD", (~isod(R[t][c])).sum(), R[t][c][~isod(R[t][c])].head(1).tolist())
good_phone = st.kontak.str.match(r"^62\d{9,12}$")
A("students", "kontak", "format nomor bukan 62xxxxxxxxxx", (~good_phone & ~isblank(st.kontak)).sum(), st.kontak[~good_phone & ~isblank(st.kontak)].head(1).tolist())
A("students", "nama", "spasi berlebih / huruf besar-kecil tidak seragam", st.nama.map(lambda x: x != norm_name(x)).sum(), st.nama[st.nama.map(lambda x: x != norm_name(x))].head(1).tolist())
for t, c, dom in [("students", "status", STATUSES), ("registrations", "status", STATUSES), ("registrations", "mode_belajar", MODES),
                  ("payments", "metode", PAY_METHODS), ("ledger", "tipe", ["masuk", "keluar"]),
                  ("ledger", "kategori", EXPENSE_CATS + [INCOME_CAT]), ("reviews", "label_sentimen", SENTIMENTS)]:
    bad = ~R[t][c].isin(dom)
    A(t, c, "nilai di luar domain (variasi penulisan)", bad.sum(), R[t][c][bad].head(2).tolist())
for c in ("level_diminta", "level_final_laoshi"):
    bad = ~asm[c].isin(SHUO)
    A("assessments", c, "penulisan level tidak seragam", bad.sum(), asm[c][bad].head(2).tolist())
for t, c in [("payments", "jumlah_idr"), ("ledger", "nominal_idr")]:
    bad = ~R[t][c].str.match(r"^\d+$")
    A(t, c, "nominal bukan angka murni (Rp/titik/koma)", bad.sum(), R[t][c][bad].head(1).tolist())
sk = pd.DataFrame({"k": st.kontak.map(norm_phone), "n": st.nama.map(lambda x: str(norm_name(x)).lower())})
A("students", "kontak+nama", "baris duplikat (kontak dan nama sama)", (sk.duplicated(keep="first") & sk.k.notna()).sum())
A("payments", "registrasi+tanggal+jumlah+metode", "baris duplikat", pd.DataFrame({
    "s": py.registration_id, "d": py.tanggal_bayar.map(parse_date), "j": py.jumlah_idr.map(parse_money), "m": py.metode.map(map_method)}).duplicated().sum())
A("ledger", "tanggal+tipe+kategori+nominal+deskripsi", "baris duplikat", pd.DataFrame({
    "d": lg.tanggal.map(parse_date), "t": lg.tipe.map(map_tipe), "k": lg.kategori.map(map_cat), "n": lg.nominal_idr.map(parse_money),
    "x": lg.deskripsi, "p": lg.payment_id}).duplicated().sum())
A("assessments", "registration_id+jenis", "lebih dari satu penilaian per jenis per pendaftaran", asm.duplicated(["registration_id", "jenis_penilaian"]).sum())
A("reviews", "student_id+teks", "ulasan ganda", pd.DataFrame({"s": rv.student_id, "t": rv.teks_ulasan.str.strip()}).duplicated().sum())
pn = asm[RUBRIC_COLS + ["skor_total"]].apply(lambda s: s.map(parse_num))
okr = pn[RUBRIC_COLS].notna().all(axis=1)
for c, w in RUBRIC:
    okr &= pn[c].between(0, 100)
weighted_sum = sum(pn[c] * w for c, w in RUBRIC)
A("assessments", "skor_total", "tidak sama dengan jumlah berbobot 6 skor rubrik", (okr & ((weighted_sum - pn.skor_total).abs() > .06)).sum())
pm = py.assign(j=py.jumlah_idr.map(parse_money)).drop_duplicates("payment_id").set_index("payment_id").j
li = lg[lg.payment_id != ""]
A("ledger", "nominal_idr", "pemasukan tidak sama dengan pembayaran terkait", (li.nominal_idr.map(parse_money).values != li.payment_id.map(pm).values).sum())
slot = cl.groupby(["period_id", "jam_mulai", "teacher_id"]).size()
A("classes", "period+jam_mulai+teacher_id", "laoshi mengajar dua kelas pada jam sama", int((slot > 1).sum()), slot[slot > 1].index.tolist()[:1])
pd.DataFrame(assess).to_csv(REP / "assessment_raw.csv", index=False)
LG("penilaian", "(semua)", "Tulis reports/assessment_raw.csv", "Daftar masalah per tabel/kolom sebelum dibersihkan", len(assess))

C = {}
C["users"] = R["users"].assign(is_aktif=lambda d: d.is_aktif.map(parse_bool))
C["teachers"] = R["teachers"].copy()
pg = R["programs"].copy()
for c in ("harga_idr", "kuota", "jumlah_pertemuan"):
    pg[c] = pg[c].astype(int)
for c in ("butuh_pretest", "is_aktif"):
    pg[c] = pg[c].map(parse_bool)
C["programs"] = pg
pe = R["periods"].copy()
for c in ("tanggal_mulai", "tanggal_selesai", "batas_dp"):
    pe[c] = pe[c].map(parse_date)
C["periods"] = pe

c = R["classes"].copy()
c["kuota"] = c.program_id.map(pg.set_index("program_id").kuota)
c["jam_selesai"] = c.jam_mulai.map(lambda h: f"{(int(h[:2]) * 60 + int(h[3:]) + 90) // 60:02d}:{(int(h[:2]) * 60 + int(h[3:]) + 90) % 60:02d}")
moved = 0
seen = {}
for i, r in c.sort_values("class_id").iterrows():
    key = (r.period_id, r.jam_mulai, r.teacher_id)
    if key in seen:
        busy = set(c[(c.period_id == r.period_id) & (c.jam_mulai == r.jam_mulai)].teacher_id)
        free = [t for t in C["teachers"].teacher_id if t not in busy]
        if free:
            c.loc[i, "teacher_id"] = free[0]
            moved += 1
            key = (r.period_id, r.jam_mulai, free[0])
    seen[key] = i
fix("classes", "Pindahkan kelas yang laoshinya bentrok", "Laoshi sama pada periode+jam sama: kelas ber-ID lebih besar dipindah ke laoshi yang kosong pada jam itu", moved)
C["classes"] = c

s = R["students"].copy()
s["nama"] = s.nama.map(norm_name)
fix("students", "Rapikan nama", "Hapus spasi ganda, huruf kapital awal kata", (R["students"].nama != s.nama).sum())
k0 = s.kontak.copy()
s["kontak"] = s.kontak.map(norm_phone)
fix("students", "Seragamkan nomor kontak", "Ambil digit; awalan 0/+62/8 -> 62; panjang 10-14 digit", ((k0 != s.kontak) & s.kontak.notna()).sum())
s["tanggal_daftar_pertama"] = s.tanggal_daftar_pertama.map(parse_date)
s["status"] = s.status.map(map_status)
s["usia"] = pd.to_numeric(s.usia, errors="coerce")
bad_age = (s.usia < 10) | (s.usia > 80)
s.loc[bad_age, "usia"] = np.nan
fix("students", "Kosongkan usia tidak wajar", "Usia di luar 10-80 -> kosong (kolom opsional), tidak diimputasi", bad_age.sum())
s["is_archived"] = s.is_archived.map(parse_bool)
bad = s.kontak.isna() | s.tanggal_daftar_pertama.isna() | s.status.isna() | s.nama.isna()
s = drop(s, bad, "students", "Karantina siswa data wajib tidak lengkap/tidak valid",
         "Kontak/tanggal/status/nama wajib; tidak ada imputasi; baris disimpan di clean/quarantine.csv", "student_id", quarantine=True)
nreg = R["registrations"].student_id.value_counts()
npay = R["payments"].student_id.value_counts()
nh = R["status_history"].student_id.value_counts()
s["_score"] = s.student_id.map(nreg).fillna(0) * 100 + s.student_id.map(npay).fillna(0) * 10 + s.student_id.map(nh).fillna(0)
s["_nama"] = s.nama.str.lower()
s = s.sort_values(["_score", "tanggal_daftar_pertama", "student_id"], ascending=[False, True, True])
s = drop(s, s.duplicated(["kontak", "_nama"], keep="first"), "students", "Hapus siswa duplikat",
         "Duplikat = kontak (ternormalisasi) + nama sama", "student_id")
fix("students", "Peringatan: kontak sama, nama beda", "Tidak dihapus; hanya ditandai untuk dicek admin (FR-10)", s.duplicated("kontak", keep=False).sum())
s = s.sort_values("student_id").drop(columns=["_score", "_nama"])
SIDS = set(s.student_id)

def orphan(df, tabel, key, ref, label):
    return drop(df, ~df[key].isin(ref), tabel, f"Hapus baris tanpa induk ({label})",
                f"{key} tidak ada di tabel induk setelah pembersihan (duplikat/karantina)", key)

g = R["registrations"].copy()
g["tanggal_daftar"] = g.tanggal_daftar.map(parse_date)
g["status"] = g.status.map(map_status)
m0 = g.mode_belajar.copy()
g["mode_belajar"] = g.mode_belajar.map(map_mode)
g["butuh_asrama"] = g.butuh_asrama.map(parse_bool)
fix("registrations", "Seragamkan status dan mode", "Huruf kecil, hapus spasi, sinonim -> domain baku", ((R["registrations"].status != g.status) | (m0 != g.mode_belajar)).sum())
g = drop(g, g.status.isna() | g.mode_belajar.isna() | g.tanggal_daftar.isna(), "registrations", "Karantina pendaftaran tidak valid",
         "Status/mode/tanggal tidak terbaca", "registration_id", quarantine=True)
g = orphan(g, "registrations", "student_id", SIDS, "siswa")
GIDS = set(g.registration_id)
it = orphan(R["registration_items"].assign(harga_idr=lambda d: d.harga_idr.astype(int)), "registration_items", "registration_id", GIDS, "pendaftaran")
tot = it.groupby("registration_id").harga_idr.sum()
chg = (g.registration_id.map(tot).astype(float) != g.harga_total_idr.astype(float))
fix("registrations", "Samakan harga_total dengan jumlah item", "harga_total_idr = SUM(registration_items.harga_idr)", chg.sum())
g["harga_total_idr"] = g.registration_id.map(tot).astype(int)
C["registrations"], C["registration_items"] = g, it
e = R["enrollments"].copy()
e = drop(e, e.duplicated(["registration_id", "item_id", "class_id"]), "enrollments", "Hapus enrollment ganda", "registrasi+item+kelas", "enrollment_id")
C["enrollments"] = orphan(e, "enrollments", "registration_id", GIDS, "pendaftaran")
last = g.merge(C["periods"][["period_id", "tanggal_mulai"]], on="period_id").sort_values(["student_id", "tanggal_mulai", "tanggal_daftar"]).groupby("student_id").status.last()
newst = s.student_id.map(last)
diff = newst.notna() & (newst != s.status)
fix("students", "Samakan status siswa dengan pendaftaran terbaru", "students.status = registrations.status pada periode terakhir", diff.sum())
s.loc[diff, "status"] = newst[diff]
C["students"] = s
h = R["status_history"].copy()
h["waktu_perubahan"] = pd.to_datetime(h.waktu_perubahan, errors="coerce")
C["status_history"] = orphan(h, "status_history", "registration_id", GIDS, "pendaftaran")

a = R["assessments"].copy()
a["tanggal"] = a.tanggal.map(parse_date)
for cc in RUBRIC_COLS + ["skor_total"]:
    a[cc] = a[cc].map(parse_num)
for cc in ("level_diminta", "level_final_laoshi"):
    a[cc] = a[cc].map(map_shuo)
fix("assessments", "Seragamkan penulisan level", "'shuo 3'/'SHUO3' -> 'Shuo 3'", ((R["assessments"].level_diminta != a.level_diminta) | (R["assessments"].level_final_laoshi != a.level_final_laoshi)).sum())
a = a.sort_values(["registration_id", "jenis_penilaian", "tanggal", "assessment_id"], ascending=[True, True, False, False])
a = drop(a, a.duplicated(["registration_id", "jenis_penilaian"], keep="first"), "assessments", "Hapus penilaian ganda per jenis per pendaftaran",
         "Pertahankan penilaian bertanggal terbaru", "assessment_id")
a = drop(a, a.level_final_laoshi.isna() | a.level_diminta.isna(), "assessments", "Karantina penilaian tanpa level", "Level diminta/final wajib (label pelatihan)", "assessment_id", quarantine=True)
oor = pd.Series(False, index=a.index)
for cc, w in RUBRIC:
    bad = (a[cc] < 0) | (a[cc] > 100)
    oor |= bad
    a.loc[bad, cc] = np.nan
fix("assessments", "Kosongkan skor di luar rentang rubrik dan beri flag", "Semua 6 skor rubrik harus 0-100; tidak ditebak", oor.sum())
weighted_clean = sum(a[cc] * w for cc, w in RUBRIC)
newtot = weighted_clean.where(a[RUBRIC_COLS].notna().all(axis=1)).round(1)
chg = ((newtot - a.skor_total).abs() > .06) | (a.skor_total.isna() & newtot.notna()) | (newtot.isna() & a.skor_total.notna())
fix("assessments", "Hitung ulang skor_total yang tidak konsisten", "skor_total = jumlah berbobot 6 skor (20%/10%); kosong jika ada skor kosong", chg.sum())
a.loc[chg, "skor_total"] = newtot[chg]
a["flag_data"] = ""
a.loc[a[RUBRIC_COLS].isna().any(axis=1), "flag_data"] = "skor_hilang"
a.loc[oor, "flag_data"] = "skor_di_luar_rentang"
fix("assessments", "Beri flag skor tidak lengkap", "Ada skor rubrik kosong -> flag_data; dikeluarkan dari data latih", (a.flag_data == "").eq(False).sum())
C["assessments"] = orphan(a, "assessments", "registration_id", GIDS, "pendaftaran").sort_values("assessment_id")

y = R["payments"].copy()
y["tanggal_bayar"] = y.tanggal_bayar.map(parse_date)
y["jumlah_idr"] = y.jumlah_idr.map(parse_money).astype("Int64")
y["metode"] = y.metode.map(map_method)
fix("payments", "Seragamkan nominal, tanggal, metode", "Hapus Rp/titik/koma desimal; tanggal hari-dulu -> ISO; sinonim metode", len(y))
y = drop(y, y.jumlah_idr.isna() | (y.jumlah_idr <= 0) | y.metode.isna() | y.tanggal_bayar.isna(), "payments", "Karantina pembayaran tidak valid",
         "Nominal <=0/tidak terbaca, metode/tanggal tidak valid", "payment_id", quarantine=True)
y = y.sort_values("payment_id")
y = drop(y, y.duplicated(["registration_id", "tanggal_bayar", "jumlah_idr", "metode", "jenis"]), "payments", "Hapus pembayaran duplikat",
         "Registrasi+tanggal+nominal+metode+jenis sama; pertahankan ID terkecil", "payment_id")
y = orphan(y, "payments", "registration_id", GIDS, "pendaftaran")
C["payments"] = y
lgc = R["ledger"].copy()
lgc["tanggal"] = lgc.tanggal.map(parse_date)
lgc["nominal_idr"] = lgc.nominal_idr.map(parse_money).astype("Int64")
lgc["tipe"] = lgc.tipe.map(map_tipe)
lgc["kategori"] = lgc.kategori.map(map_cat)
fix("ledger", "Seragamkan tanggal, nominal, tipe, kategori", "Format ISO, angka murni, domain baku", len(lgc))
lgc = drop(lgc, lgc.tanggal.isna() | lgc.nominal_idr.isna() | (lgc.nominal_idr <= 0) | lgc.tipe.isna() | lgc.kategori.isna(), "ledger",
           "Karantina transaksi tidak valid", "Tanggal/nominal/tipe/kategori tidak terbaca", "tx_id", quarantine=True)
pay_amt = y.set_index("payment_id").jumlah_idr
lgc = drop(lgc, (lgc.payment_id != "") & ~lgc.payment_id.isin(pay_amt.index), "ledger", "Hapus pemasukan tanpa pembayaran induk", "payment_id tidak ada di payments bersih", "tx_id")
isin = lgc.payment_id != ""
diff = isin & (lgc.nominal_idr != lgc.payment_id.map(pay_amt))
fix("ledger", "Koreksi nominal pemasukan dari payments", "Baris ber-payment_id: nominal = payments.jumlah_idr (sumber kebenaran)", diff.sum())
lgc.loc[isin, "nominal_idr"] = lgc.loc[isin, "payment_id"].map(pay_amt)
lgc = lgc.sort_values("tx_id")
C["ledger"] = drop(lgc, lgc.duplicated(["tanggal", "tipe", "kategori", "deskripsi", "nominal_idr", "payment_id"]), "ledger",
                   "Hapus transaksi kas duplikat", "Semua kolom bisnis sama; pertahankan ID terkecil", "tx_id")

f = R["refunds"].copy()
f["tanggal_permintaan"] = f.tanggal_permintaan.map(parse_date)
for cc in ("sudah_ikut_kelas", "dapat_dipertimbangkan"):
    f[cc] = f[cc].map(parse_bool)
C["refunds"] = orphan(f, "refunds", "registration_id", GIDS, "pendaftaran")
v = R["reviews"].copy()
v["tanggal"] = v.tanggal.map(parse_date)
v["teks_ulasan"] = v.teks_ulasan.str.strip()
v["label_sentimen"] = v.label_sentimen.map(map_sent)
v["rating"] = v.rating.astype(int)
fix("reviews", "Rapikan teks dan label sentimen", "strip; Positif/POS -> positif; Negatif/NEG -> negatif", (R["reviews"].label_sentimen != v.label_sentimen).sum())
v = v.sort_values("review_id")
v = drop(v, v.duplicated(["student_id", "teks_ulasan", "tanggal"]), "reviews", "Hapus ulasan ganda", "Siswa+teks+tanggal sama", "review_id")
C["reviews"] = orphan(v, "reviews", "student_id", SIDS, "siswa")

rp = C["registrations"][["registration_id", "student_id", "harga_total_idr"]].copy()
paid = C["payments"].groupby("registration_id").jumlah_idr.sum()
rp["total_dibayar"] = rp.registration_id.map(paid).fillna(0).astype(int)
rp["sisa_tagihan"] = rp.harga_total_idr - rp.total_dibayar
rp["status_pembayaran"] = np.where(rp.sisa_tagihan <= 0, "lunas", "belum lunas")
C["registration_payment_summary"] = rp
led = C["ledger"].copy()
led["bulan"] = led.tanggal.dt.strftime("%Y-%m")
lb = led.groupby("bulan").apply(lambda d: pd.Series({"jumlah_transaksi": len(d), "total_masuk": int(d.loc[d.tipe == "masuk", "nominal_idr"].sum()),
                                                      "total_keluar": int(d.loc[d.tipe == "keluar", "nominal_idr"].sum())})).reset_index()
lb["saldo"] = lb.total_masuk - lb.total_keluar
C["laporan_bulanan"] = lb
LG("penyediaan", "registration_payment_summary", "Bangun ringkasan pembayaran per pendaftaran", "tagihan vs total pembayaran", len(rp))
LG("penyediaan", "laporan_bulanan", "Bangun laporan bulanan dari buku kas", "SUM per bulan", len(lb))

mlb = C["assessments"]
mlb = mlb[(mlb.flag_data == "") & mlb[RUBRIC_COLS + ["skor_total"]].notna().all(axis=1)].copy()
mlb["level_diminta_n"] = mlb.level_diminta.map(lvl_n)
mlb = mlb[["student_id", "jenis_penilaian", "level_diminta_n"] + RUBRIC_COLS + ["skor_total", "level_final_laoshi"]]
rs = np.random.default_rng(42)
ids = mlb.student_id.unique().astype(object)
rs.shuffle(ids)
n_test = round(len(ids) * .2)
test_ids = set(ids[:n_test])
C["ml_train"], C["ml_test"] = mlb[~mlb.student_id.isin(test_ids)], mlb[mlb.student_id.isin(test_ids)]
LG("penyediaan", "ml_level", "Split latih/uji 80/20 per siswa", "seed=42; hanya penilaian lengkap tanpa flag; split sebelum preprocessing", len(mlb))

DATECOLS = {"periods": ["tanggal_mulai", "tanggal_selesai", "batas_dp"], "students": ["tanggal_daftar_pertama"], "registrations": ["tanggal_daftar"],
            "assessments": ["tanggal"], "payments": ["tanggal_bayar"], "ledger": ["tanggal"], "refunds": ["tanggal_permintaan"], "reviews": ["tanggal"]}
INTCOLS = {"programs": ["harga_idr", "kuota", "jumlah_pertemuan"], "classes": ["kuota"], "students": ["usia"], "registrations": ["harga_total_idr"],
           "registration_items": ["harga_idr"], "payments": ["jumlah_idr"], "ledger": ["nominal_idr"], "reviews": ["rating"],
           "registration_payment_summary": ["harga_total_idr", "total_dibayar", "sisa_tagihan"], "laporan_bulanan": ["jumlah_transaksi", "total_masuk", "total_keluar", "saldo"],
           "ml_level": ["level_diminta_n"]}

def write(df, name, schema):
    df = df.copy()
    df["label_data"] = LABEL
    for c_ in DATECOLS.get(schema, []):
        df[c_] = pd.to_datetime(df[c_]).dt.strftime("%Y-%m-%d")
    for c_ in INTCOLS.get(schema, []):
        df[c_] = pd.to_numeric(df[c_]).astype("Int64")
    if schema == "status_history":
        df["waktu_perubahan"] = pd.to_datetime(df.waktu_perubahan).dt.strftime("%Y-%m-%d %H:%M:%S")
    for c_ in RUBRIC_COLS + ["skor_total"]:
        if c_ in df:
            df[c_] = df[c_].round(1)
    df[cols(schema)].to_csv(name, index=False)

for t in INPUT_TABLES + DERIVED:
    write(C[t], CLEAN / f"{t}.csv", t)
write(C["ml_train"], ML / "level_train.csv", "ml_level")
write(C["ml_test"], ML / "level_test.csv", "ml_level")
pd.DataFrame(quar, columns=["tabel", "id", "alasan", "data"]).to_csv(CLEAN / "quarantine.csv", index=False)
pd.DataFrame(log).to_csv(REP / "wrangling_log.csv", index=False)
pd.DataFrame({"tabel": list(RAWN), "baris_raw": list(RAWN.values())}).to_csv(REP / "raw_row_counts.csv", index=False)
print("bersih:", {t: len(C[t]) for t in INPUT_TABLES})
print("karantina:", len(quar), "| masalah terdeteksi:", len(assess), "| latih/uji:", len(C["ml_train"]), len(C["ml_test"]))
