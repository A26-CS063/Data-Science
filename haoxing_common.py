from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TODAY = pd.Timestamp("2026-11-18")
LABEL = "DUMMY"

STATUSES = ["calon", "terdaftar", "aktif", "selesai", "batal"]
MODES = ["online", "offline"]
PRETEST_STATUS = ["tidak_perlu", "belum", "sudah", "dilewati"]
JENIS_PROGRAM = ["hsk", "grammar", "shuo", "basic", "paket"]
ASSESS_TYPES = ["pretest_wawancara", "nilai_akhir_kelas"]
PAY_METHODS = ["tunai", "transfer", "qris"]
PAY_TYPES = ["dp", "cicilan", "pelunasan"]
CANCEL_REASONS = ["jadwal_bentrok", "level_tidak_sesuai", "biaya", "lainnya"]
CANCEL_STAGES = ["sebelum_mulai", "berhenti"]
EXPENSE_CATS = ["gaji_pengajar", "sewa_studio", "internet_listrik", "iklan", "operasional_lain"]
INCOME_CAT = "pembayaran_siswa"
SENTIMENTS = ["positif", "negatif"]
SHUO = [f"Shuo {i}" for i in range(1, 6)]
HSK_CERT = ["HSK 1", "HSK 2", "HSK 3", "HSK 4"]
SLOTS = ["07:00", "08:45", "10:30", "13:00", "14:45", "16:30", "18:15"]
ROOMS = [f"{r} {x}" for r in ["Chongqing", "Xinjiang", "Chengdu", "Beijing", "Shanghai"] for x in "AB"]

RUBRIC = [
    ("skor_pelafalan", 0.20),
    ("skor_kelancaran", 0.20),
    ("skor_tata_bahasa", 0.20),
    ("skor_kosakata", 0.20),
    ("skor_nada", 0.10),
    ("skor_komunikasi", 0.10),
]
RUBRIC_COLS = [c for c, _ in RUBRIC]
RUBRIC_WEIGHTS = dict(RUBRIC)
MIN_SCORE_SHUO_3_5 = 70
PASS_MIN = {1: 60, 2: 60, 3: 70, 4: 70, 5: 70}

T, I, F, D, DT, H, B = ("teks", "bilangan bulat", "desimal", "tanggal (YYYY-MM-DD)",
                        "waktu (YYYY-MM-DD HH:MM:SS)", "jam (HH:MM)", "boolean")
LBL = ("label_data", T, "Y", "Penanda sumber data.", "Selalu 'DUMMY'.")

SCHEMA = {
 "users": [("user_id", T, "Y", "", ""), ("email", T, "Y", "", ""), ("nama", T, "Y", "", ""), ("role", T, "Y", "", ""), ("is_aktif", B, "Y", "", ""), LBL],
 "teachers": [("teacher_id", T, "Y", "", ""), ("nama", T, "Y", "", ""), ("spesialisasi", T, "Y", "", ""), LBL],
 "programs": [("program_id", T, "Y", "", ""), ("nama_program", T, "Y", "", ""), ("jenis", T, "Y", "", ""), ("level_kode", T, "Y", "", ""),
              ("mode_tersedia", T, "Y", "", ""), ("harga_idr", I, "Y", "", ""), ("kuota", I, "Y", "", ""), ("jumlah_pertemuan", I, "Y", "", ""),
              ("butuh_pretest", B, "Y", "", ""), ("syarat_sertifikat_hsk", T, "N", "", ""), ("komponen_paket", T, "N", "", ""), ("is_aktif", B, "Y", "", ""), LBL],
 "periods": [("period_id", T, "Y", "", ""), ("bulan", T, "Y", "", ""), ("tanggal_mulai", D, "Y", "", ""), ("tanggal_selesai", D, "Y", "", ""), ("batas_dp", D, "Y", "", ""), LBL],
 "classes": [("class_id", T, "Y", "", ""), ("period_id", T, "Y", "", ""), ("program_id", T, "Y", "", ""), ("kelompok", T, "Y", "", ""),
             ("teacher_id", T, "Y", "", ""), ("ruang", T, "Y", "", ""), ("jam_mulai", H, "Y", "", ""), ("jam_selesai", H, "Y", "", ""), ("kuota", I, "Y", "", ""), LBL],
 "students": [("student_id", T, "Y", "", ""), ("kode_siswa", T, "Y", "", ""), ("nama", T, "Y", "", ""), ("kontak", T, "Y", "", ""),
              ("alamat_kota", T, "N", "", ""), ("usia", I, "N", "", ""), ("sertifikat_hsk_tertinggi", T, "N", "", ""),
              ("tanggal_daftar_pertama", D, "Y", "", ""), ("status", T, "Y", "", ""), ("is_archived", B, "Y", "", ""), ("catatan", T, "N", "", ""), LBL],
 "registrations": [("registration_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("period_id", T, "Y", "", ""), ("tanggal_daftar", D, "Y", "", ""),
                   ("jenis_siswa", T, "Y", "", ""), ("mode_belajar", T, "Y", "", ""), ("butuh_asrama", B, "Y", "", ""), ("status", T, "Y", "", ""),
                   ("pretest_status", T, "Y", "", ""), ("harga_total_idr", I, "Y", "", ""), LBL],
 "registration_items": [("item_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("program_id", T, "Y", "", ""),
                        ("program_diminta_id", T, "Y", "", ""), ("harga_idr", I, "Y", "", ""), LBL],
 "enrollments": [("enrollment_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("item_id", T, "Y", "", ""),
                 ("student_id", T, "Y", "", ""), ("class_id", T, "Y", "", ""), LBL],
 "assessments": [("assessment_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("jenis_penilaian", T, "Y", "", ""),
                 ("level_diminta", T, "Y", "", ""), ("penilai_id", T, "Y", "", ""), ("tanggal", D, "Y", "", ""),
                 ("skor_pelafalan", F, "N", "", ""), ("skor_kelancaran", F, "N", "", ""), ("skor_tata_bahasa", F, "N", "", ""),
                 ("skor_kosakata", F, "N", "", ""), ("skor_nada", F, "N", "", ""), ("skor_komunikasi", F, "N", "", ""),
                 ("skor_total", F, "N", "", ""), ("level_saran_model", T, "N", "", ""), ("level_final_laoshi", T, "Y", "", ""),
                 ("catatan_laoshi", T, "N", "", ""), ("flag_data", T, "N", "", ""), LBL],
 "status_history": [("history_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("status_lama", T, "N", "", ""),
                    ("status_baru", T, "Y", "", ""), ("tahap_batal", T, "N", "", ""), ("alasan_kategori", T, "N", "", ""),
                    ("alasan_catatan", T, "N", "", ""), ("diubah_oleh", T, "Y", "", ""), ("waktu_perubahan", DT, "Y", "", ""), LBL],
 "payments": [("payment_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("tanggal_bayar", D, "Y", "", ""),
              ("jumlah_idr", I, "Y", "", ""), ("metode", T, "Y", "", ""), ("jenis", T, "Y", "", ""), ("diinput_oleh", T, "Y", "", ""), LBL],
 "ledger": [("tx_id", T, "Y", "", ""), ("tanggal", D, "Y", "", ""), ("tipe", T, "Y", "", ""), ("kategori", T, "Y", "", ""),
            ("deskripsi", T, "N", "", ""), ("nominal_idr", I, "Y", "", ""), ("payment_id", T, "N", "", ""), LBL],
 "refunds": [("refund_id", T, "Y", "", ""), ("registration_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("tanggal_permintaan", D, "Y", "", ""),
             ("alasan", T, "Y", "", ""), ("sudah_ikut_kelas", B, "Y", "", ""), ("dapat_dipertimbangkan", B, "Y", "", ""), ("catatan", T, "N", "", ""), LBL],
 "reviews": [("review_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("tanggal", D, "Y", "", ""), ("rating", I, "Y", "", ""),
             ("teks_ulasan", T, "Y", "", ""), ("label_sentimen", T, "Y", "", ""), ("sumber_label", T, "Y", "", ""), LBL],
 "registration_payment_summary": [("registration_id", T, "Y", "", ""), ("student_id", T, "Y", "", ""), ("harga_total_idr", I, "Y", "", ""),
                                  ("total_dibayar", I, "Y", "", ""), ("sisa_tagihan", I, "Y", "", ""), ("status_pembayaran", T, "Y", "", ""), LBL],
 "laporan_bulanan": [("bulan", T, "Y", "", ""), ("jumlah_transaksi", I, "Y", "", ""), ("total_masuk", I, "Y", "", ""), ("total_keluar", I, "Y", "", ""), ("saldo", I, "Y", "", ""), LBL],
 "ml_level": [("student_id", T, "Y", "", ""), ("jenis_penilaian", T, "Y", "", ""), ("level_diminta_n", I, "Y", "", ""),
              ("skor_pelafalan", F, "Y", "", ""), ("skor_kelancaran", F, "Y", "", ""), ("skor_tata_bahasa", F, "Y", "", ""),
              ("skor_kosakata", F, "Y", "", ""), ("skor_nada", F, "Y", "", ""), ("skor_komunikasi", F, "Y", "", ""),
              ("skor_total", F, "Y", "", ""), ("level_final_laoshi", T, "Y", "", ""), LBL],
}

DERIVED = ["registration_payment_summary", "laporan_bulanan"]
INPUT_TABLES = ["users", "teachers", "programs", "periods", "classes", "students", "registrations",
                "registration_items", "enrollments", "assessments", "status_history", "payments", "ledger",
                "refunds", "reviews"]

def cols(table):
    return [c[0] for c in SCHEMA[table]]

def lvl_n(s):
    return int(str(s).split()[-1])
