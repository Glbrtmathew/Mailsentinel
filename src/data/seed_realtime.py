"""Generate ~220 realistic synthetic incoming emails and ingest them via the real-time ETL pipeline."""

from __future__ import annotations

import argparse
import random
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from backend.app.schemas.api_schemas import PredictRequest
from backend.app.services.prediction_service import PredictionService
from src.data.db import EmailRecord, PredictionRecord, get_engine, init_db

PHISHING_TEMPLATES = [
    (
        "URGENT: Perubahan Rekening Pembayaran Invoice {inv}",
        "finance-{tag}@vendor-portal-verify.xyz",
        "urgent-billing-{tag}@gmail.com",
        (
            "Halo Tim Keuangan {org},\n"
            "Mohon segera proses transfer dana pembayaran tagihan sebesar {amount_idr} sebelum jatuh tempo hari ini pukul 16:00 WIB.\n"
            "Rekening vendor kami baru saja diperbarui ke Bank Mandiri nomor rekening {acct} a.n. PT Mitra {tag}.\n"
            "Unduh rincian invoice di http://192.168.{ip1}.{ip2}/invoice/{inv}/verify.html\n"
            "Lampiran terenkripsi: invoice_{inv}.pdf.exe\n"
            "Terima kasih,\nDirektur Keuangan {org}"
        ),
    ),
    (
        "Action Required: Your {brand} Corporate Account Will Be Suspended",
        "security-alert@{brand_low}-support-login.tk",
        "helpdesk-{tag}@mail-verify.top",
        (
            "Dear Employee,\n"
            "We detected an unauthorized login attempt to your {brand} mailbox from an unknown device.\n"
            "Your corporate credentials will expire within 2 hours unless you verify your password immediately at:\n"
            "http://bit.ly/{brand_low}-verify-{tag}\n"
            "Failure to confirm now will lock your payroll and email access.\n"
            "IT Security Operations"
        ),
    ),
    (
        "Confidential CEO Request — Wire Transfer Needed Today ({inv})",
        "ceo.office@{org_low}-exec.click",
        "executive.desk.{tag}@outlook.com",
        (
            "Hi,\n"
            "I am currently in an acquisition board meeting and cannot take calls. Please process an urgent confidential wire transfer "
            "of {amount_usd} to our legal escrow account {acct} (Routing 021000021) for Reference {inv}.\n"
            "Confirm remittance receipt here: http://tinyurl.com/wire-confirm-{tag}\n"
            "See attached file: wire_instructions_{tag}.xlsm\n"
            "Sent from executive mobile"
        ),
    ),
    (
        "Pemberitahuan Blokir Rekening & Pembaruan Token {brand}",
        "cs@{brand_low}-keamanan.xyz",
        "verifikasi-{tag}@yahoo.com",
        (
            "Nasabah Yth,\n"
            "Sistem keamanan mendeteksi transaksi mencurigakan senilai {amount_idr} pada akun {brand} Anda.\n"
            "Segera lakukan verifikasi identitas dan perbarui kata sandi melalui tautan resmi berikut agar akun tidak diblokir permanen:\n"
            "http://auth-{brand_low}.secure-check.gq/login?ref={tag}\n"
            "Jangan abaikan peringatan darurat ini."
        ),
    ),
    (
        "Overdue Remittance Notice — Payment Hold {inv}",
        "ar-billing@global-logistics-{tag}.pw",
        "remit-{tag}@proton.me",
        (
            "Attention Accounts Payable,\n"
            "Your invoice {inv} totaling {amount_usd} is past due. Shipment release is suspended until payment confirmation is uploaded.\n"
            "Download revised bank details and customs manifest at http://{ip1}.45.18.{ip2}/portal/auth@{brand_low}.com\n"
            "Attached document: customs_release_{tag}.zip\n"
            "Billing Compliance Team"
        ),
    ),
    (
        "HR Payroll Direct Deposit Update Required ASAP",
        "payroll-update@hr-benefits-{tag}.xyz",
        "hr-payroll-{tag}@gmail.com",
        (
            "Hello,\n"
            "Our payroll portal migration requires all staff to re-confirm direct deposit bank account details before Friday 5 PM.\n"
            "Click immediately to update your salary deposit routing: http://hr-portal-{tag}.work/login/payroll\n"
            "Attached form: salary_update_{tag}.html\n"
            "Human Resources Payroll"
        ),
    ),
]

LEGIT_TEMPLATES = [
    (
        "Re: Jadwal Rapat Evaluasi Mingguan Tim Operasional ({inv})",
        "rina.kusuma@perusahaan-internal.co.id",
        "rina.kusuma@perusahaan-internal.co.id",
        (
            "Halo rekan-rekan,\n"
            "Berikut kami sampaikan ringkasan agenda rapat evaluasi mingguan hari Kamis pukul 10:00 WIB di Ruang Rapat Utama.\n"
            "Materi presentasi dan catatan progres proyek kuartal ini sudah dirapikan untuk bahan diskusi bersama.\n"
            "Mohon konfirmasi kehadiran sebelum Rabu sore.\n"
            "Salam,\nRina Kusuma"
        ),
    ),
    (
        "Minutes of Meeting: Q4 Architecture & Database Sync ({tag})",
        "budi.santoso@teknologi-nusantara.id",
        "budi.santoso@teknologi-nusantara.id",
        (
            "Selamat siang tim,\n"
            "Terima kasih atas partisipasinya pada sesi sinkronisasi arsitektur pagi ini. "
            "Seluruh dokumentasi API dan jadwal pemeliharaan server akhir pekan sudah diperbarui pada repositori internal.\n"
            "Silakan tinjau bagian catatan rilis dan kabari bila ada penyesuaian jadwal pengujian.\n"
            "Terima kasih,\nBudi Santoso"
        ),
    ),
    (
        "Re: Monthly Volume & Operations Report for {org}",
        "eileen.ponton@enron.com",
        "eileen.ponton@enron.com",
        (
            "Hi Team,\n"
            "Please find the updated monthly volume schedule and reconciliation notes for {org} attached as report_{tag}.xls.\n"
            "Our operations desk confirmed the nominated figures match yesterday's log without discrepancies.\n"
            "Let me know if you need any clarification before tomorrow's morning call.\n"
            "Best regards,\nEileen"
        ),
    ),
    (
        "Undangan Pelatihan Keamanan Informasi Karyawan — Batch {tag}",
        "diklat@instansi-pusat.go.id",
        "diklat@instansi-pusat.go.id",
        (
            "Yth. Bapak/Ibu Pegawai,\n"
            "Kami mengundang seluruh staf untuk mengikuti sesi sosialisasi kesadaran keamanan informasi dan tata kelola data "
            "yang akan dilaksanakan secara daring pada hari Selasa pukul 09:30 WIB.\n"
            "Silakan melihat panduan peserta pada buku saku internal.\n"
            "Hormat kami,\nBagian Pengembangan SDM"
        ),
    ),
    (
        "Re: Pull Request Review & Staging Deployment Notes #{tag}",
        "andi.wijaya@dev-platform.io",
        "andi.wijaya@dev-platform.io",
        (
            "Hi team,\n"
            "The staging build for release candidate #{tag} passed all automated unit tests and integration checks.\n"
            "No schema breaking changes are included in this patch. We plan to roll out during the standard maintenance window.\n"
            "Cheers,\nAndi"
        ),
    ),
]

BRANDS = [
    "Microsoft", "Office365", "Mandiri", "BCA", "BNI", "BRI", "DocuSign", "PayPal",
    "GoogleWorkspace", "Slack", "Zoom", "Salesforce", "SAP", "Oracle", "Dropbox", "Adobe",
]
ORGS = [
    "Nusantara Corp", "Surya Energi", "Cipta Karya", "Global Trade", "Mitra Sejahtera", "Pacific Holdings",
    "Bintang Timur", "Garuda Logistics", "Mega Konstruksi", "Samudra Jaya", "Prima Medika", "Sentosa Retail",
    "Delta Finansial", "Andalas Telecom", "Kencana Properti", "Wijaya Manufaktur",
]
TOPICS_LEGIT = [
    "anggaran operasional", "pemeliharaan jaringan", "audit internal", "pengadaan server",
    "rekonsiliasi pajak", "evaluasi vendor", "pelatihan karyawan", "migrasi basis data",
    "jadwal pengiriman", "laporan produksi", "tinjauan kontrak", "perencanaan kuartal",
    "uji penetrasi", "pencadangan data", "pembaharuan lisensi", "rapat koordinasi",
    "arsitektur cloud", "manajemen risiko", "pemantauan SLA", "kalender libur",
]
PERSON_NAMES = [
    "Rina Kusuma", "Budi Santoso", "Andi Wijaya", "Siti Rahma", "Dewi Lestari", "Hendra Gunawan",
    "Fajar Pratama", "Nadia Putri", "Rizky Ramadhan", "Taufik Hidayat", "Maya Sari", "Agus Salim",
    "Eileen Ponton", "Sarah Jenkins", "Michael Chen", "David Brooks", "Laura Miller", "Kevin Park",
]
LOCATIONS = [
    "Jakarta Pusat", "Surabaya", "Bandung", "Medan", "Semarang", "Yogyakarta",
    "Makassar", "Balikpapan", "Houston", "Singapore", "Denpasar", "Tangerang",
]
AMOUNTS_IDR = ["Rp 45.000.000", "Rp 125.000.000", "Rp 87.500.000", "Rp 210.000.000", "Rp 64.250.000"]
AMOUNTS_USD = ["$18,400.00", "$48,500.00", "$92,000.00", "$31,750.00", "$14,900.00"]


def seed_synthetic_realtime(count: int = 220, seed: int = 2026) -> dict[str, int]:
    """Generate `count` realistic emails and run them through the real-time ETL + ML pipeline."""
    rng = random.Random(seed)
    engine = get_engine()
    init_db(engine)

    service = PredictionService()
    service.load_artifacts()

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    created_count = 0
    phishing_count = 0
    legit_count = 0

    with Session(engine) as session:
        for i in range(count):
            is_phish_template = rng.random() < 0.56
            tag = f"{rng.choice(['alpha', 'beta', 'delta', 'omega', 'sigma', 'prime', 'nexus', 'core'])}{1000 + i}"
            inv = f"INV-{2026}-{2000 + i}"
            brand = rng.choice(BRANDS)
            org = rng.choice(ORGS)
            topic = rng.choice(TOPICS_LEGIT)
            person = rng.choice(PERSON_NAMES)
            city = rng.choice(LOCATIONS)
            acct = f"{rng.randint(1000000000, 9999999999)}"
            ip1 = rng.randint(172, 203)
            ip2 = rng.randint(10, 240)

            if is_phish_template:
                subj_t, sender_t, reply_t, body_t = rng.choice(PHISHING_TEMPLATES)
                extra_line = f"\nKode Referensi Berkas: {tag}-{city.lower().replace(' ', '')}-{topic.replace(' ', '-')}"
            else:
                subj_t, sender_t, reply_t, body_t = rng.choice(LEGIT_TEMPLATES)
                extra_line = f"\nTopik pembahasan: {topic} cabang {city} bersama {person} ({org}, kode {tag})."

            ctx = {
                "tag": tag,
                "inv": inv,
                "brand": brand,
                "brand_low": brand.lower(),
                "org": org,
                "org_low": org.lower().replace(" ", "-"),
                "acct": acct,
                "ip1": ip1,
                "ip2": ip2,
                "amount_idr": rng.choice(AMOUNTS_IDR),
                "amount_usd": rng.choice(AMOUNTS_USD),
            }

            subject = subj_t.format(**ctx)
            sender = sender_t.format(**ctx)
            reply_to = reply_t.format(**ctx)
            body = body_t.format(**ctx) + extra_line
            model_choice = "xgboost" if i % 4 != 0 else "logreg"

            req = PredictRequest(
                text=body,
                subject=subject,
                sender=sender,
                reply_to=reply_to,
                model_name=model_choice,
                include_explanation=True,
                include_entities=True,
                persist=True,
                source="realtime_check",
            )
            resp = service.predict_one(req, db=session)

            # Sebar timestamp secara realistis dalam 48 jam terakhir agar grafik tren per jam akurat
            if resp.email_id is not None:
                offset_minutes = int((count - i) * (48 * 60 / max(1, count))) + rng.randint(0, 8)
                ts = now_utc - timedelta(minutes=offset_minutes)
                email_obj = session.query(EmailRecord).filter(EmailRecord.email_id == resp.email_id).first()
                if email_obj is not None:
                    email_obj.created_at = ts
                pred_obj = (
                    session.query(PredictionRecord)
                    .filter(PredictionRecord.email_id == resp.email_id)
                    .order_by(PredictionRecord.prediction_id.desc())
                    .first()
                )
                if pred_obj is not None:
                    pred_obj.predicted_at = ts
                session.commit()

            created_count += 1
            if resp.predicted_label == 1:
                phishing_count += 1
            else:
                legit_count += 1

    return {
        "total_processed": created_count,
        "predicted_phishing": phishing_count,
        "predicted_legitimate": legit_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic real-time emails through MailSentinel ETL.")
    parser.add_argument("--count", type=int, default=220, help="Number of synthetic emails to process")
    args = parser.parse_args()
    summary = seed_synthetic_realtime(count=args.count)
    print("Seed Real-Time Summary:", summary)


if __name__ == "__main__":
    main()
