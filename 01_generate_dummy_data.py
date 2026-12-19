#!/usr/bin/env python3
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
from haoxing_common import *

SEED = 42
rng = np.random.default_rng(SEED)
random.seed(SEED)
RAW = ROOT / "raw"
RAW.mkdir(parents=True, exist_ok=True)
GOLD = Path(os.environ["GOLD_DIR"]) if os.environ.get("GOLD_DIR") else None
if GOLD:
    GOLD.mkdir(parents=True, exist_ok=True)
DAY = pd.Timedelta(days=1)

FIRST = ["Andi", "Budi", "Citra", "Dewi", "Eka", "Fajar", "Gita", "Hendra", "Indah", "Joko", "Kartika", "Lukman",
         "Maya", "Nadia", "Oscar", "Putri", "Qori", "Rizky", "Sari", "Tono", "Umar", "Vina", "Wulan", "Yusuf", "Zahra",
         "Alvin", "Bella", "Cahya", "Dimas", "Elsa", "Farhan", "Grace", "Hana", "Ivan", "Jessica", "Kevin", "Lina",
         "Michael", "Nova", "Olivia", "Prasetyo", "Rina", "Steven", "Tania", "Vincent", "Winda", "Yolanda", "Agus",
         "Bayu", "Clara", "Dian", "Fitri", "Galih", "Hasan", "Intan", "Jihan", "Khalid", "Laila", "Mirza", "Nabila"]
LAST = ["Santoso", "Wijaya", "Hartono", "Susanto", "Lim", "Tan", "Gunawan", "Pratama", "Saputra", "Kurniawan", "Halim",
        "Setiawan", "Wibowo", "Nugroho", "Chandra", "Hidayat", "Rahman", "Utami", "Lestari", "Permata", "Sutanto",
        "Tanoto", "Wong", "Liem", "Yusuf", "Fauzi", "Ramadhan", "Maulana", "Siregar", "Nasution", "Harahap", "Lubis",
        "Ginting", "Sembiring", "Amir", "Syahputra", "Kusuma", "Anggraeni", "Mahendra", "Rosadi"]
KOTA = ["Pare", "Kediri", "Surabaya", "Malang", "Makassar", "Medan", "Ambon", "Kendari", "Bekasi", "Jakarta",
        "Palembang", "Mataram", "Luwu", "Palu", "Pontianak", "Samarinda", "Semarang", "Bandung", "Malaysia"]
KOTA_W = np.array([.22, .05, .07, .05, .07, .05, .04, .04, .05, .06, .04, .04, .03, .03, .03, .03, .03, .03, .04])
KOTA_W = KOTA_W / KOTA_W.sum()

HSK = [("HSK 1", 750000, ""), ("HSK 2", 850000, "HSK 1"), ("HSK 3", 950000, "HSK 2"),
       ("HSK 4A", 1150000, "HSK 3"), ("HSK 4B", 1150000, "HSK 3")]
GRAM = [("Grammar 1", 400000), ("Grammar 2", 400000), ("Grammar 3", 400000), ("Grammar 4A", 450000), ("Grammar 4B", 450000)]
SHUOP = [("Shuo 1", 300000), ("Shuo 2", 350000), ("Shuo 3", 400000), ("Shuo 4", 500000), ("Shuo 5", 500000)]
BASIC = [("Hanzi Basic", 300000), ("Grammar Basic", 300000), ("Shuo Basic", 300000)]
PAKET = [("Paket Basic", 800000, "Hanzi Basic|Grammar Basic|Shuo Basic", ""),
         ("Paket HSK 1", 1250000, "HSK 1|Grammar 1|Shuo 1", ""),
         ("Paket HSK 2", 1500000, "HSK 2|Grammar 2|Shuo 2", "HSK 1"),
         ("Paket HSK 3", 1700000, "HSK 3|Grammar 3|Shuo 3", "HSK 2"),
         ("Paket HSK 4", 2000000, "HSK 4A|Grammar 4A|Shuo 4", "HSK 3")]
prog_rows = []
for n, p, c in HSK:
    prog_rows.append((n, "hsk", n, "online,offline", p, False, c, ""))
for n, p in GRAM:
    prog_rows.append((n, "grammar", n, "online,offline", p, False, "", ""))
for n, p in SHUOP:
    prog_rows.append((n, "shuo", n, "online,offline", p, n in ("Shuo 3", "Shuo 4", "Shuo 5"), "", ""))
for n, p in BASIC:
    prog_rows.append((n, "basic", "Basic", "online,offline", p, False, "", ""))
for n, p, k, c in PAKET:
    prog_rows.append((n, "paket", n, "offline", p, n in ("Paket HSK 3", "Paket HSK 4"), c, k))
programs = pd.DataFrame(prog_rows, columns=["nama_program", "jenis", "level_kode", "mode_tersedia", "harga_idr",
                                            "butuh_pretest", "syarat_sertifikat_hsk", "komponen_paket"])
programs.insert(0, "program_id", [f"P{i:02d}" for i in range(1, len(programs) + 1)])
programs["kuota"], programs["jumlah_pertemuan"], programs["is_aktif"] = 15, 20, True
PID = dict(zip(programs.nama_program, programs.program_id))
PRICE = dict(zip(programs.nama_program, programs.harga_idr))
KOMP = {r.nama_program: r.komponen_paket.split("|") for r in programs.itertuples() if r.komponen_paket}
CERT_REQ = {n: c for n, _, c in HSK}
for n, _, k, c in PAKET:
    CERT_REQ[n] = c
HSK_NAMES = [n for n, _, _ in HSK]
GRAM_NAMES = [n for n, _ in GRAM]

def components(name):
    return KOMP.get(name, [name])

TEACHERS = [("T01", "Tirza", "HSK 4A, Grammar 2, Grammar 4A, Shuo 2"), ("T02", "Ay", "HSK 2, Hanzi Basic, Shuo 1"),
            ("T03", "Arvil", "HSK 1"), ("T04", "Madan", "HSK 4B, Grammar 4B, Shuo 2, Shuo 3, Shuo 4"),
            ("T05", "Atta", "HSK 3, Grammar 3, Shuo 1, Shuo 2"), ("T06", "Valdy", "Grammar 1, Grammar Basic, Shuo Basic"),
            ("T07", "Rani", "tambahan fiktif"), ("T08", "Beni", "tambahan fiktif"),
            ("T09", "Citra", "tambahan fiktif"), ("T10", "Dedi", "tambahan fiktif")]
teachers = pd.DataFrame(TEACHERS, columns=["teacher_id", "nama", "spesialisasi"])
PREF = {"HSK 1": ["T03"], "HSK 2": ["T02"], "HSK 3": ["T05"], "HSK 4A": ["T01"], "HSK 4B": ["T04"],
        "Grammar 1": ["T06"], "Grammar 2": ["T01"], "Grammar 3": ["T05"], "Grammar 4A": ["T01"], "Grammar 4B": ["T04"],
        "Shuo 1": ["T05", "T02"], "Shuo 2": ["T01", "T05", "T04"], "Shuo 3": ["T04"], "Shuo 4": ["T04"],
        "Shuo 5": ["T04", "T01"], "Hanzi Basic": ["T02"], "Grammar Basic": ["T06"], "Shuo Basic": ["T06"]}
users = pd.DataFrame([("U01", "admin1@haoxing.example", "Admin Satu", "admin", True),
                      ("U02", "admin2@haoxing.example", "Admin Dua", "admin", True),
                      ("U03", "owner@haoxing.example", "Pemilik Haoxing", "owner", True)],
                     columns=["user_id", "email", "nama", "role", "is_aktif"])

def pick_start(y, m):
    ds = [d for d in range(10, 15) if pd.Timestamp(y, m, d).weekday() < 5]
    return pd.Timestamp(y, m, random.choice(ds))

periods = []
for m in range(6, 13):
    s = pd.Timestamp(2026, m, 11) if m == 11 else pick_start(2026, m)
    e = pd.Timestamp(np.busday_offset(s.date(), 19, roll="forward"))
    periods.append(dict(period_id=f"PR2026{m:02d}", bulan=f"2026-{m:02d}", tanggal_mulai=s, tanggal_selesai=e,
                        batas_dp=s - DAY))
periods_df = pd.DataFrame(periods)
N_NEW = [150, 165, 200, 170, 155, 140, 60]

CLASSES = {k: [] for k in range(len(periods))}

def make_class(k, name, avoid):
    cl = CLASSES[k]
    tch_all = [t[0] for t in TEACHERS]
    order = PREF.get(name, []) + [t for t in tch_all if t not in PREF.get(name, [])]
    slots = [s for s in SLOTS if s not in avoid]
    random.shuffle(slots)
    for t in order:
        for sl in slots:
            if any(c["teacher"] == t and c["slot"] == sl for c in cl):
                continue
            rooms = [r for r in ROOMS if not any(c["ruang"] == r and c["slot"] == sl for c in cl)]
            if not rooms:
                continue
            grp = sum(1 for c in cl if c["name"] == name)
            c = dict(period=k, name=name, kelompok="ABCDEFGH"[grp], teacher=t, ruang=random.choice(rooms), slot=sl, n=0)
            cl.append(c)
            return c
    raise RuntimeError("slot kelas habis")

def get_class(k, name, avoid):
    cands = [c for c in CLASSES[k] if c["name"] == name and c["n"] < 15 and c["slot"] not in avoid]
    c = max(cands, key=lambda c: c["n"]) if cands else make_class(k, name, avoid)
    c["n"] += 1
    return c

BUNDLES = [(["Shuo 1"], .19), (["Shuo 2"], .10), (["Shuo 3"], .07), (["Shuo 4"], .04), (["Shuo 5"], .01),
           (["Shuo Basic"], .03), (["Hanzi Basic"], .02), (["Grammar Basic"], .01), (["Paket Basic"], .03),
           (["HSK 1"], .04), (["HSK 2"], .04), (["HSK 3"], .03), (["HSK 4A"], .02), (["HSK 4B"], .03),
           (["Grammar 1"], .01), (["Grammar 2"], .02), (["Grammar 3"], .02), (["Grammar 4A"], .01),
           (["HSK 2", "Shuo 1"], .03), (["HSK 3", "Grammar 3"], .03), (["HSK 4B", "Shuo 4"], .04),
           (["HSK 1", "Grammar 1"], .02), (["HSK 1", "Shuo 1"], .02),
           (["Paket HSK 1"], .04), (["Paket HSK 2"], .05), (["Paket HSK 3"], .04), (["Paket HSK 4"], .01)]
BW = np.array([w for _, w in BUNDLES])
BW = BW / BW.sum()
A_MEAN = {1: 20, 2: 38, 3: 66, 4: 74, 5: 80}

def shuo_req(names):
    for nm in names:
        for comp in components(nm):
            if comp.startswith("Shuo ") and comp != "Shuo Basic":
                return int(comp.split()[1]), nm, comp
    return None

def rubric(a):
    out = {}
    for c, w in RUBRIC:
        out[c] = float(round(np.clip(a + rng.normal(0, 7), 0, 100) * 2) / 2)
    out["skor_total"] = round(sum(out[c] * w for c, w in RUBRIC), 1)
    return out

def place(total, req):
    if total >= MIN_SCORE_SHUO_3_5:
        lvl = req
        if total < 80 and rng.random() < .10:
            lvl = max(1, req - 1)
    elif total >= 60 and req >= 4 and rng.random() < .40:
        lvl = 3
    elif total >= 45:
        lvl = 2
    else:
        lvl = 1
    return min(lvl, req)

def pass_level(total, n):
    ok = total >= PASS_MIN[n]
    if rng.random() < .08:
        ok = not ok
    return (min(n + 1, 5) if ok else n), ok

def ts(date, h0=9, h1=20):
    d = pd.Timestamp(date).normalize() + pd.Timedelta(hours=int(rng.integers(h0, h1)), minutes=int(rng.integers(0, 60)),
                                                     seconds=int(rng.integers(0, 60)))
    return min(d, TODAY + pd.Timedelta(hours=23, minutes=59))

def r50(x):
    return int(round(x / 50000) * 50000)

used_phone = set()

def new_phone():
    while True:
        p = "62" + random.choice(["812", "813", "821", "852", "857", "878", "895"]) + \
            "".join(str(random.randint(0, 9)) for _ in range(random.choice([7, 8])))
        if p not in used_phone:
            used_phone.add(p)
            return p

NOTES = ["Minta jadwal pagi", "Untuk persiapan kerja di perusahaan tambang", "Referensi dari teman", "Persiapan HSK",
         "Ingin tinggal di asrama", "Persiapan studi ke Tiongkok"]
UID = [0]
ALL_STUDENTS, ALL_REGS = [], []

def new_student(names, first_date):
    UID[0] += 1
    sr = shuo_req(names)
    a = float(np.clip(rng.normal(A_MEAN[sr[0]] if sr else 35, 14 if sr else 20), 3, 98))
    cert = ""
    for nm in names:
        for comp in components(nm):
            if comp in CERT_REQ and CERT_REQ[comp]:
                cert = max(cert, CERT_REQ[comp]) if cert else CERT_REQ[comp]
    if not cert and rng.random() < .07:
        cert = random.choice(["HSK 1", "HSK 2"]) if not any(components(n)[0].startswith("HSK") for n in names) else ""
    s = dict(uid=UID[0], nama=f"{random.choice(FIRST)} {random.choice(LAST)}", kontak=new_phone(),
             kota=str(rng.choice(KOTA, p=KOTA_W)), usia=int(np.clip(rng.normal(25, 7), 16, 50)), cert=cert, a=a,
             first=first_date, regs=[], catatan=random.choice(NOTES) if rng.random() < .10 else "")
    ALL_STUDENTS.append(s)
    return s

def next_names(reg, student):
    out = []
    for it in reg["items"]:
        nm = it["final"]
        if nm == "Paket Basic":
            out.append("Paket HSK 1")
        elif nm.startswith("Paket HSK"):
            n = int(nm[-1])
            if n == 4:
                continue
            if rng.random() < .65:
                student["cert"] = f"HSK {n}"
                out.append(f"Paket HSK {n + 1}")
            else:
                out.append(nm)
        elif nm in HSK_NAMES:
            i = HSK_NAMES.index(nm)
            if nm == "HSK 4B":
                if rng.random() < .65:
                    student["cert"] = "HSK 4"
                continue
            if nm == "HSK 4A":
                if rng.random() < .85:
                    out.append("HSK 4B")
                else:
                    out.append(nm)
                continue
            if rng.random() < .65:
                student["cert"] = f"HSK {i + 1}"
                out.append(HSK_NAMES[i + 1])
            else:
                out.append(nm)
        elif nm in GRAM_NAMES:
            i = GRAM_NAMES.index(nm)
            if i == 4:
                continue
            out.append(GRAM_NAMES[i + 1] if rng.random() < .8 else nm)
        elif nm == "Hanzi Basic":
            out.append("HSK 1")
        elif nm == "Grammar Basic":
            out.append("Grammar 1")
        elif nm == "Shuo Basic":
            out.append("Shuo 1")
        elif nm.startswith("Shuo "):
            lf = reg.get("shuo_next")
            if lf is not None:
                out.append(f"Shuo {lf}")
    seen, res = set(), []
    for n in out:
        if n not in seen:
            seen.add(n)
            res.append(n)
    return res

def build_registration(student, k, names, jenis):
    per = periods[k]
    s0, e0 = per["tanggal_mulai"], per["tanggal_selesai"]
    lo, hi = s0 - (35 if s0 > TODAY else 28) * DAY, min(s0 - DAY, TODAY)
    days = pd.date_range(lo, hi)
    w = np.exp(np.asarray((days - s0).days, dtype=float) / 9.0)
    reg_date = pd.Timestamp(rng.choice(days.values, p=w / w.sum()))
    if s0 <= TODAY:
        x = rng.random()
        p_stop = .05 if e0 < TODAY else .015
        if x < .08:
            status, tahap = "batal", "sebelum_mulai"
        elif x < .08 + p_stop:
            status, tahap = "batal", "berhenti"
        else:
            status, tahap = ("selesai" if e0 < TODAY else "aktif"), ""
    else:
        x = rng.random()
        status, tahap = (("calon", "") if x < .30 else ("terdaftar", "") if x < .85 else ("batal", "sebelum_mulai"))
    sr = shuo_req(names) if jenis == "baru" else None
    need_pre = bool(sr and sr[0] >= 3)
    if not need_pre:
        pre = "tidak_perlu"
    elif status in ("aktif", "selesai") or tahap == "berhenti":
        pre = "sudah"
    elif status == "batal":
        pre = str(rng.choice(["sudah", "belum", "dilewati"], p=[.45, .40, .15]))
    elif status == "calon":
        pre = str(rng.choice(["belum", "sudah", "dilewati"], p=[.80, .10, .10]))
    else:
        pre = str(rng.choice(["sudah", "belum", "dilewati"], p=[.40, .50, .10]))
    mode = "offline" if any(n.startswith("Paket") for n in names) else str(rng.choice(MODES, p=[.25, .75]))
    asrama = bool(mode == "offline" and student["kota"] != "Pare" and rng.random() < (.55 if any(n.startswith("Paket") for n in names) else .22))
    r = dict(student=student, k=k, date=reg_date, jenis=jenis, mode=mode, asrama=asrama, status=status, tahap=tahap,
             pre=pre, items=[dict(req=n, final=n, shuo_final=None) for n in names], assess=[], pay=[], hist=[],
             enroll=[], reason=None)
    student["regs"].append(r)
    ALL_REGS.append(r)
    if pre == "sudah" and sr:
        n, nm, comp = sr
        sc = rubric(student["a"])
        lvl = place(sc["skor_total"], n)
        for it in r["items"]:
            if it["req"] == nm:
                if nm == comp:
                    it["final"] = f"Shuo {lvl}"
                else:
                    it["shuo_final"] = f"Shuo {lvl}"
        r["assess"].append(dict(jenis="pretest_wawancara", level_diminta=f"Shuo {n}", penilai=random.choice(["T04", "T01", "T05"]),
                                tanggal=min(reg_date + int(rng.integers(0, 5)) * DAY, TODAY), **sc, level_final=f"Shuo {lvl}",
                                catatan="Diturunkan: belum cukup lancar" if lvl < n else ""))
    return r

prev_selesai = []
for k, per in enumerate(periods):
    s0, e0 = per["tanggal_mulai"], per["tanggal_selesai"]
    cur = []
    for st_, names in prev_selesai:
        if rng.random() < .45:
            nn = next_names(st_["last"], st_)
            if nn:
                r = build_registration(st_, k, nn, "lanjutan")
                cur.append(r)
    for _ in range(N_NEW[k]):
        names = BUNDLES[int(rng.choice(len(BUNDLES), p=BW))][0]
        st_ = new_student(names, None)
        cur.append(build_registration(st_, k, list(names), "baru"))
        st_["first"] = st_["regs"][0]["date"]
    cur.sort(key=lambda r: (r["date"], r["student"]["uid"]))
    for r in cur:
        st_ = r["student"]
        for it in r["items"]:
            it["price"] = PRICE[it["final"]]
        r["total"] = sum(it["price"] for it in r["items"])
        if r["status"] in ("terdaftar", "aktif", "selesai"):
            used = set()
            for it in r["items"]:
                comps = components(it["final"])
                for comp in comps:
                    if it["shuo_final"] and comp.startswith("Shuo ") and comp != "Shuo Basic":
                        comp = it["shuo_final"]
                    c = get_class(k, comp, used)
                    used.add(c["slot"])
                    r["enroll"].append((it, c))
        if r["status"] == "selesai":
            sh = [it for it in r["items"] if it["final"].startswith("Shuo ") and it["final"] != "Shuo Basic"]
            n = None
            if sh:
                n = int(sh[0]["final"].split()[1])
            elif any(it["final"].startswith("Paket HSK") and shuo_req([it["final"]]) for it in r["items"]):
                pk = [it for it in r["items"] if it["final"].startswith("Paket HSK")][0]
                n = int((pk["shuo_final"] or shuo_req([pk["final"]])[2]).split()[1])
            if n:
                w_ = 0.15 if n <= 2 else 0.35
                ae = w_ * (st_["a"] + 5) + (1 - w_) * rng.normal(PASS_MIN[n] + 13, 11)
                sc = rubric(float(np.clip(ae, 3, 99)))
                lvl, ok = pass_level(sc["skor_total"], n)
                r["shuo_next"] = lvl
                r["assess"].append(dict(jenis="nilai_akhir_kelas", level_diminta=f"Shuo {n}", penilai=random.choice(["T04", "T01", "T05", "T02"]),
                                        tanggal=e0, **sc, level_final=f"Shuo {lvl}", catatan=""))
                st_["a"] = float(np.clip(ae + (4 if ok else 0), 3, 98))
            else:
                r["shuo_next"] = None
        total, st = r["total"], r["status"]
        x = rng.random()
        if st == "aktif":
            plan = "full" if x < .90 else "dp"
        elif st == "selesai":
            plan = "full" if x < .97 else "dp"
        elif st == "terdaftar":
            plan = "none" if x < .35 else "dp" if x < .70 else "full"
        elif st == "calon":
            plan = "none"
        elif r["tahap"] == "berhenti":
            plan = "dp" if x < .20 else "full"
        else:
            plan = "none" if x < .50 else "dp" if x < .90 else "full"
        if plan != "none":
            d1 = min(r["date"] + int(rng.integers(0, 4)) * DAY, s0 - DAY, TODAY)
            amounts = ([total] if (plan == "full" and rng.random() < .6) else
                       [r50(total * rng.uniform(.3, .6))] if plan == "dp" else None)
            if amounts is None:
                dp = r50(total * rng.uniform(.3, .6))
                dp = min(max(dp, 50000), total - 50000)
                amounts = [dp, total - dp]
            if amounts[0] >= total and len(amounts) == 1 and plan == "dp":
                amounts = [total - 50000]
            d = d1
            cum = 0
            for i, a in enumerate(amounts):
                if i > 0:
                    d = min(d + int(rng.integers(2, 13)) * DAY, TODAY, s0 + 10 * DAY)
                cum += a
                jenis = "pelunasan" if cum == total else ("dp" if i == 0 else "cicilan")
                r["pay"].append(dict(tanggal=d, jumlah=int(a), metode=str(rng.choice(PAY_METHODS, p=[.40, .45, .15])),
                                     jenis=jenis, oleh=random.choice(["U01", "U02"])))
        u = random.choice(["U01", "U02"])
        t = ts(r["date"])
        r["hist"].append(dict(lama="", baru="calon", t=t, u=u))
        if st != "calon":
            via_terdaftar = st != "batal" or bool(r["pay"]) or rng.random() < .5 or r["tahap"] == "berhenti"
            if via_terdaftar:
                t = max(t, ts(min(r["date"] + int(rng.integers(0, 4)) * DAY, TODAY)))
                r["hist"].append(dict(lama="calon", baru="terdaftar", t=t, u=u))
            if st in ("aktif", "selesai") or r["tahap"] == "berhenti":
                t = max(t, ts(s0, 6, 9))
                r["hist"].append(dict(lama="terdaftar", baru="aktif", t=t, u=u))
            if st == "selesai":
                r["hist"].append(dict(lama="aktif", baru="selesai", t=max(t, ts(e0, 17, 20)), u=u))
            if st == "batal":
                kat = str(rng.choice(CANCEL_REASONS, p=[.25, .20, .35, .20]))
                notes = {"jadwal_bentrok": "Jadwal kerja berubah", "level_tidak_sesuai": "Merasa level tidak sesuai",
                         "biaya": "Biaya di luar anggaran", "lainnya": "Pindah kota"}
                if r["tahap"] == "berhenti":
                    bt = max(t, ts(min(s0 + int(rng.integers(2, 12)) * DAY, TODAY)))
                    lama = "aktif"
                else:
                    bt = max(t, ts(min(r["date"] + int(rng.integers(1, 15)) * DAY, s0 - DAY, TODAY)))
                    lama = r["hist"][-1]["baru"]
                r["hist"].append(dict(lama=lama, baru="batal", t=bt, u=u, tahap=r["tahap"], kat=kat,
                                      cat=notes[kat] if rng.random() < .6 else ""))
                r["reason"] = bt
    prev_selesai = [(r["student"], None) for r in cur if r["status"] == "selesai"]
    for r in cur:
        r["student"]["last"] = r

cls_rows = []
for k in CLASSES:
    for c in sorted(CLASSES[k], key=lambda c: (PID[c["name"]], c["kelompok"])):
        cls_rows.append(c)
for i, c in enumerate(cls_rows, 1):
    c["id"] = f"C{i:04d}"
classes_df = pd.DataFrame([dict(class_id=c["id"], period_id=periods[c["period"]]["period_id"], program_id=PID[c["name"]],
                                kelompok=c["kelompok"], teacher_id=c["teacher"], ruang=c["ruang"], jam_mulai=c["slot"],
                                jam_selesai=f"{(int(c['slot'][:2]) * 60 + int(c['slot'][3:]) + 90) // 60:02d}:{(int(c['slot'][:2]) * 60 + int(c['slot'][3:]) + 90) % 60:02d}",
                                kuota=15) for c in cls_rows])
ALL_STUDENTS.sort(key=lambda s: (s["first"], s["uid"]))
for i, s in enumerate(ALL_STUDENTS, 1):
    s["id"] = f"S{i:04d}"
ALL_REGS.sort(key=lambda r: (r["date"], r["student"]["uid"]))
for i, r in enumerate(ALL_REGS, 1):
    r["id"] = f"G{i:04d}"
students_rows, reg_rows, item_rows, enr_rows, asm_rows, hist_rows, pay_rows, led_rows, ref_rows, rev_rows = ([] for _ in range(10))
iid = eid = hid = 0
for r in ALL_REGS:
    st_ = r["student"]
    reg_rows.append(dict(registration_id=r["id"], student_id=st_["id"], period_id=periods[r["k"]]["period_id"],
                         tanggal_daftar=r["date"], jenis_siswa=r["jenis"], mode_belajar=r["mode"], butuh_asrama=r["asrama"],
                         status=r["status"], pretest_status=r["pre"], harga_total_idr=r["total"]))
    for it in r["items"]:
        iid += 1
        it["id"] = f"IT{iid:04d}"
        item_rows.append(dict(item_id=it["id"], registration_id=r["id"], program_id=PID[it["final"]],
                              program_diminta_id=PID[it["req"]], harga_idr=it["price"]))
    for it, c in r["enroll"]:
        eid += 1
        enr_rows.append(dict(enrollment_id=f"E{eid:05d}", registration_id=r["id"], item_id=it["id"], student_id=st_["id"],
                             class_id=c["id"]))
    for a in r["assess"]:
        asm_rows.append(dict(student_id=st_["id"], registration_id=r["id"], jenis_penilaian=a["jenis"],
                             level_diminta=a["level_diminta"], penilai_id=a["penilai"], tanggal=a["tanggal"],
                             **{c: a[c] for c in RUBRIC_COLS}, skor_total=a["skor_total"], level_saran_model="",
                             level_final_laoshi=a["level_final"], catatan_laoshi=a["catatan"], flag_data=""))
    for h in r["hist"]:
        hid += 1
        hist_rows.append(dict(history_id="", registration_id=r["id"], student_id=st_["id"], status_lama=h["lama"],
                              status_baru=h["baru"], tahap_batal=h.get("tahap", ""), alasan_kategori=h.get("kat", ""),
                              alasan_catatan=h.get("cat", ""), diubah_oleh=h["u"], waktu_perubahan=h["t"]))
    for p in r["pay"]:
        pay_rows.append(dict(registration_id=r["id"], student_id=st_["id"], tanggal_bayar=p["tanggal"], jumlah_idr=p["jumlah"],
                             metode=p["metode"], jenis=p["jenis"], diinput_oleh=p["oleh"]))
    if r["status"] == "batal" and r["pay"] and rng.random() < (.50 if r["tahap"] == "sebelum_mulai" else .35):
        ikut = r["tahap"] == "berhenti"
        ref_rows.append(dict(registration_id=r["id"], student_id=st_["id"],
                             tanggal_permintaan=min(r["reason"].normalize() + int(rng.integers(0, 6)) * DAY, TODAY),
                             alasan=random.choice(["Jadwal tidak cocok", "Merasa level tidak sesuai", "Kendala biaya", "Pindah kota", "Berubah pikiran"]),
                             sudah_ikut_kelas=ikut, dapat_dipertimbangkan=not ikut,
                             catatan="Sudah ikut kelas: tidak dapat refund" if ikut else ("Dipertimbangkan pemilik" if rng.random() < .5 else "")))
for s in ALL_STUDENTS:
    last = max(s["regs"], key=lambda r: r["k"])
    s["status"] = last["status"]
    students_rows.append(dict(student_id=s["id"], kode_siswa=f"HX-2026-{s['id'][1:]}", nama=s["nama"], kontak=s["kontak"],
                              alamat_kota=s["kota"], usia=s["usia"], sertifikat_hsk_tertinggi=s["cert"],
                              tanggal_daftar_pertama=s["first"], status=s["status"],
                              is_archived=bool(s["status"] == "batal" and rng.random() < .05), catatan=s["catatan"]))
for r in ALL_REGS:
    if r["status"] == "selesai" and rng.random() < .28:
        pos = rng.random() < .75
        nm = random.choice([it["final"] for it in r["items"]])
        POS = [f"Kelas {nm} sangat membantu", "Laoshi sabar dan jelas menjelaskan", "Materi mudah dipahami",
               "Jadwal sesuai dan tertib", "Latihan percakapan sangat membantu", "Admin responsif dan ramah",
               "Asrama nyaman dan dekat kelas", "Saya akan lanjut ke level berikutnya"]
        NEG = [f"Kelas {nm} terlalu cepat", "Jadwal sempat bentrok dan harus diatur ulang", "Koneksi kelas online sering putus",
               "Balasan admin lambat", "Level kelas kurang sesuai dengan kemampuan", "Harga terasa mahal",
               "Jam malam asrama terlalu ketat", "Informasi pembayaran membingungkan"]
        txt = ". ".join(dict.fromkeys([random.choice(POS if pos else NEG), random.choice(POS if pos else NEG)])) + "."
        rev_rows.append(dict(student_id=r["student"]["id"], tanggal=min(periods[r["k"]]["tanggal_selesai"] + int(rng.integers(0, 6)) * DAY, TODAY),
                             rating=int(rng.choice([4, 5] if pos else [1, 2])), teks_ulasan=txt,
                             label_sentimen="positif" if pos else "negatif", sumber_label="sintetis_templat"))

def idcol(df, col, prefix, width, sort=None):
    df = df.sort_values(sort, kind="stable").reset_index(drop=True) if sort else df
    df.insert(0, col, [f"{prefix}{i:0{width}d}" for i in range(1, len(df) + 1)])
    return df

hist_df = pd.DataFrame(hist_rows).sort_values(["registration_id", "waktu_perubahan"], kind="stable").reset_index(drop=True)
hist_df["history_id"] = [f"H{i:05d}" for i in range(1, len(hist_df) + 1)]
pay_df = idcol(pd.DataFrame(pay_rows), "payment_id", "PY", 4, ["tanggal_bayar", "registration_id"])
asm_df = idcol(pd.DataFrame(asm_rows), "assessment_id", "A", 4, ["tanggal", "registration_id"])
ref_df = idcol(pd.DataFrame(ref_rows), "refund_id", "R", 3, ["tanggal_permintaan", "registration_id"])
rev_df = idcol(pd.DataFrame(rev_rows), "review_id", "RV", 4, ["tanggal", "student_id"])
led = [dict(tanggal=r.tanggal_bayar, tipe="masuk", kategori=INCOME_CAT, deskripsi=f"Pembayaran {r.registration_id} ({r.jenis})",
            nominal_idr=int(r.jumlah_idr), payment_id=r.payment_id) for r in pay_df.itertuples()]
for m in pd.period_range("2026-06", "2026-11", freq="M"):
    def d_(day):
        return pd.Timestamp(year=m.year, month=m.month, day=day)
    led.append(dict(tanggal=d_(5), tipe="keluar", kategori="sewa_studio", deskripsi="Sewa studio dan asrama", nominal_idr=6000000, payment_id=""))
    led.append(dict(tanggal=d_(7), tipe="keluar", kategori="internet_listrik", deskripsi="Internet dan listrik", nominal_idr=r50(rng.uniform(1.0e6, 1.8e6)), payment_id=""))
    led.append(dict(tanggal=d_(15), tipe="keluar", kategori="iklan", deskripsi="Iklan Instagram/TikTok", nominal_idr=r50(rng.uniform(1.5e6, 5e6)), payment_id=""))
    led.append(dict(tanggal=d_(18), tipe="keluar", kategori="operasional_lain", deskripsi="ATK dan konsumsi", nominal_idr=r50(rng.uniform(.5e6, 1.5e6)), payment_id=""))
    for t in teachers.itertuples():
        led.append(dict(tanggal=d_(25), tipe="keluar", kategori="gaji_pengajar", deskripsi=f"Honor Laoshi {t.nama}",
                        nominal_idr=r50(rng.uniform(6e6, 12e6)), payment_id=""))
ledger = pd.DataFrame(led)
ledger = ledger[ledger.tanggal <= TODAY].sort_values(["tanggal", "tipe"], kind="stable").reset_index(drop=True)
ledger.insert(0, "tx_id", [f"TX{i:04d}" for i in range(1, len(ledger) + 1)])

gold = dict(users=users, teachers=teachers, programs=programs, periods=periods_df, classes=classes_df,
            students=pd.DataFrame(students_rows), registrations=pd.DataFrame(reg_rows),
            registration_items=pd.DataFrame(item_rows), enrollments=pd.DataFrame(enr_rows), assessments=asm_df,
            status_history=hist_df, payments=pay_df, ledger=ledger, refunds=ref_df, reviews=rev_df)
for t, df in gold.items():
    df["label_data"] = LABEL
    gold[t] = df[cols(t)].copy()
if GOLD:
    for t, df in gold.items():
        df.to_csv(GOLD / f"{t}.csv", index=False)

raw = {t: df.copy() for t, df in gold.items()}

def fdate(d, probs=(.6, .25, .15)):
    d = pd.Timestamp(d)
    return [d.strftime("%Y-%m-%d"), d.strftime("%d/%m/%Y"), d.strftime("%d-%m-%Y")][int(rng.choice(3, p=probs))]

def fphone(p):
    loc = "0" + p[2:]
    return [p, loc, "+62 " + p[2:5] + "-" + p[5:9] + "-" + p[9:], loc[:4] + "-" + loc[4:8] + "-" + loc[8:]][int(rng.integers(0, 4))]

def fmoney(v):
    s = f"{int(v):,}".replace(",", ".")
    return [f"Rp {s}", f"Rp{s}", s, str(int(v)), s + ",00"][int(rng.integers(0, 5))]

def iso(df, c):
    df[c] = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in df[c]]

st = raw["students"].copy()
st["tanggal_daftar_pertama"] = [fdate(d) for d in st.tanggal_daftar_pertama]
st["kontak"] = [fphone(p) for p in st.kontak]
st["nama"] = [random.choice([n.upper(), n.lower(), "  " + n, n.replace(" ", "  ")]) if rng.random() < .06 else n for n in st.nama]
SYN = {"calon": ["prospek", "Calon", "CALON "], "terdaftar": ["daftar", "Terdaftar", "registered"],
       "aktif": ["Aktif", "AKTIF ", "active"], "selesai": ["Selesai", "lulus", "SELESAI "],
       "batal": ["cancel", "dibatalkan", "Batal", "batal "]}
st["status"] = [random.choice(SYN[s]) if rng.random() < .10 else s for s in st.status]
st["usia"] = st.usia.astype("object")
for i in rng.choice(len(st), 5, replace=False):
    st.loc[i, "usia"] = int(random.choice([0, 3, 120, 150]))
paid_students = set(gold["payments"].student_id)
cand = [i for i, (s, x) in enumerate(zip(gold["students"].student_id, gold["students"].status))
        if s not in paid_students and x in ("calon", "batal")]
miss_contact = [int(i) for i in rng.choice(cand, 6, replace=False)]
for i in miss_contact:
    st.loc[i, "kontak"] = ""
base = [int(i) for i in rng.choice(len(st), 70, replace=False) if int(i) not in miss_contact][:30]
dups, nxt = [], len(ALL_STUDENTS)
for i in base:
    nxt += 1
    r = gold["students"].iloc[i].copy()
    r.student_id, r.kode_siswa = f"S{nxt:04d}", f"HX-2026-{nxt:04d}"
    r.kontak = fphone(r.kontak)
    r.nama = random.choice([r.nama.upper(), r.nama.lower(), r.nama])
    r.tanggal_daftar_pertama = fdate(pd.Timestamp(r.tanggal_daftar_pertama) + int(rng.integers(0, 2)) * DAY)
    r.status, r.is_archived = "calon", False
    dups.append(r)
raw["students"] = pd.concat([st, pd.DataFrame(dups)], ignore_index=True)

rg = raw["registrations"].copy()
rg["tanggal_daftar"] = [fdate(d) for d in rg.tanggal_daftar]
rg["status"] = [random.choice(SYN[s]) if rng.random() < .08 else s for s in rg.status]
MSYN = {"online": ["Online", "ONLINE", "daring", " online"], "offline": ["Offline", "tatap muka", "luring", "offline "]}
rg["mode_belajar"] = [random.choice(MSYN[m]) if rng.random() < .07 else m for m in rg.mode_belajar]
raw["registrations"] = rg

pr = raw["assessments"].copy()
pr["tanggal"] = [fdate(d) for d in pr.tanggal]
idx = list(pr.index)
random.shuffle(idx)
miss_i, oor_i, tot_i, dup_i = idx[:8], idx[8:12], idx[12:18], idx[18:24]
for c in RUBRIC_COLS + ["skor_total"]:
    pr[c] = pr[c].astype("object")
extra = []
for i in dup_i:
    r = pr.loc[i].copy()
    r.assessment_id = f"A9{len(extra) + 1:03d}"
    r.tanggal = (pd.Timestamp(gold["assessments"].loc[i, "tanggal"]) - 2 * DAY).strftime("%Y-%m-%d")
    for c, w in RUBRIC:
        r[c] = float(np.clip(round((float(r[c]) + rng.normal(0, 6)) * 2) / 2, 0, 100))
    r.skor_total = round(sum(float(r[c]) * w for c, w in RUBRIC), 1)
    extra.append(r)
for i in miss_i:
    pr.loc[i, ["skor_pelafalan", "skor_total"]] = ["", ""]
for i, (c, v) in zip(oor_i, [("skor_nada", 125), ("skor_kelancaran", 115), ("skor_komunikasi", -2), ("skor_kosakata", 200)]):
    pr.loc[i, c] = v
for i in tot_i:
    pr.loc[i, "skor_total"] = round(float(gold["assessments"].loc[i, "skor_total"]) + 7, 1)
pr = pd.concat([pr, pd.DataFrame(extra)], ignore_index=True)
for c in RUBRIC_COLS + ["skor_total"]:
    pr[c] = [(f"{float(x):.1f}".replace(".", ",") if rng.random() < .5 else f"{float(x):.1f}") if str(x) not in ("", "nan") else "" for x in pr[c]]
for c in ("level_diminta", "level_final_laoshi"):
    pr[c] = [random.choice([l.replace(" ", ""), l.lower(), l.upper()]) if rng.random() < .08 else l for l in pr[c]]
raw["assessments"] = pr

pay = raw["payments"].copy()
dup_p = pay.sample(10, random_state=SEED).copy()
dup_p["payment_id"] = [f"PY9{i + 1:03d}" for i in range(len(dup_p))]
pay = pd.concat([pay, dup_p], ignore_index=True)
pay["jumlah_idr"] = [fmoney(v) for v in pay.jumlah_idr]
pay["tanggal_bayar"] = [fdate(d) for d in pay.tanggal_bayar]
MET = {"tunai": ["cash", "Tunai", "TUNAI"], "transfer": ["TF", "Transfer Bank", "transfer "], "qris": ["QRIS", "Qris"]}
pay["metode"] = [random.choice(MET[m]) if rng.random() < .15 else m for m in pay.metode]
raw["payments"] = pay

lg = raw["ledger"].copy()
inc = list(lg.index[lg.tipe == "masuk"])
lg["nominal_idr"] = lg.nominal_idr.astype("object")
for i in random.sample(inc, 3):
    lg.loc[i, "nominal_idr"] = int(lg.loc[i, "nominal_idr"]) + random.choice([100000, 50000, -50000])
dup_l = lg.sample(5, random_state=SEED).copy()
dup_l["tx_id"] = [f"TX9{i + 1:03d}" for i in range(len(dup_l))]
lg = pd.concat([lg, dup_l], ignore_index=True)
lg["nominal_idr"] = [fmoney(v) for v in lg.nominal_idr]
lg["tanggal"] = [fdate(d) for d in lg.tanggal]
lg["tipe"] = [{"masuk": random.choice(["Masuk", "IN", "masuk"]), "keluar": random.choice(["Keluar", "OUT", "keluar"])}[t]
              if rng.random() < .10 else t for t in lg.tipe]
lg["kategori"] = [random.choice([k.replace("_", " ").title(), k.upper(), k]) if rng.random() < .10 else k for k in lg.kategori]
raw["ledger"] = lg

cl = raw["classes"].copy()
pairs, used = [], set()
rows = cl.to_dict("records")
for a in rows:
    for b in rows:
        if (a["class_id"] < b["class_id"] and a["period_id"] == b["period_id"] and a["jam_mulai"] == b["jam_mulai"]
                and a["teacher_id"] != b["teacher_id"] and a["class_id"] not in used and b["class_id"] not in used):
            pairs.append((a, b))
            used |= {a["class_id"], b["class_id"]}
            break
    if len(pairs) >= 2:
        break
for a, b in pairs:
    cl.loc[cl.class_id == b["class_id"], "teacher_id"] = a["teacher_id"]
raw["classes"] = cl

rv = raw["reviews"].copy()
rv["tanggal"] = rv.tanggal.astype(str).str[:10]
rv = pd.concat([rv, rv.sample(5, random_state=SEED).assign(review_id=lambda x: [f"RV9{i + 1:03d}" for i in range(len(x))])], ignore_index=True)
rv["label_sentimen"] = [random.choice({"positif": ["Positif", "POS", "positif"], "negatif": ["Negatif", "NEG", "negatif"]}[l])
                        if rng.random() < .10 else l for l in rv.label_sentimen]
rv["teks_ulasan"] = [("  " + t + " ") if rng.random() < .05 else t for t in rv.teks_ulasan]
raw["reviews"] = rv

for t, c in [("periods", "tanggal_mulai"), ("periods", "tanggal_selesai"), ("periods", "batas_dp"),
             ("refunds", "tanggal_permintaan")]:
    iso(raw[t], c)
raw["status_history"]["waktu_perubahan"] = [pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S") for x in raw["status_history"].waktu_perubahan]

for t, df in raw.items():
    df.to_csv(RAW / f"{t}_raw.csv", index=False)
print({t: len(df) for t, df in raw.items()})
