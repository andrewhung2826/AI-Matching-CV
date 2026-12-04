"""Quantitative evaluation of PII recall, technical false positives, and log safety."""

from __future__ import annotations

import io
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pii.anonymizer import anonymize_text  # noqa: E402

TECH_TRAPS = [
    "Node.js",
    "React.js",
    "Next.js",
    "ASP.NET",
    "2021 - 2024",
    "2020-2023",
    "GPA: 3.6/4.0",
    "Python 3.13",
]


@dataclass(frozen=True)
class SyntheticCVSample:
    sample_id: str
    language: str
    text: str
    pii_ground_truth: dict[str, list[str]]
    traps: list[str]


def build_synthetic_dataset() -> list[SyntheticCVSample]:
    """Generate 30 diverse synthetic CV samples (15 Vietnamese, 15 English) with tech traps."""
    vn_names = [
        "Nguyễn Văn An",
        "Trần Thị Minh Thư",
        "Lê Hoàng Phúc",
        "Phạm Ngọc Quỳnh Anh",
        "Hoàng Minh Tuấn",
        "Vũ Thị Lan Hương",
        "Đặng Quốc Bảo",
        "Bùi Thanh Tùng",
        "Đỗ Phương Thảo",
        "Ngô Đức Mạnh",
        "Dương Khánh Linh",
        "Lý Hải Đăng",
        "Trịnh Hồng Nhung",
        "Phan Nhật Minh",
        "Võ Thị Kim Ngân",
    ]
    vn_phones = [
        "0912 345 678",
        "0987.654.321",
        "0903-456-789",
        "+84 912 888 999",
        "(+84) 934-567-890",
        "84 918 222 333",
        "0365123456",
        "0778 901 234",
        "(028) 3822 1234",
        "024-3765-4321",
        "+84-90-123-4567",
        "0868.111.222",
        "84912345678",
        "+84919888777",
        "84987654321",
    ]
    vn_addresses = [
        "123 Nguyễn Trãi, Thanh Xuân, Hà Nội",
        "45 Lê Lợi, Quận 1, TP. Hồ Chí Minh",
        "88 Trần Hưng Đạo, Hải Châu, Đà Nẵng",
        "12 Xuân Thủy, Cầu Giấy, Hà Nội",
        "210 Điện Biên Phủ, Bình Thạnh, TP.HCM",
        "79 Lý Thường Kiệt, Hoàn Kiếm, Hà Nội",
        "15 Nguyễn Huệ, Quận 1, TP. Hồ Chí Minh",
        "302 Cách Mạng Tháng 8, Quận 3, TP.HCM",
        "56 Hoàng Diệu, Ba Đình, Hà Nội",
        "90 Võ Văn Tần, Quận 3, TP.HCM",
        "14 Lê Duẩn, Hải Châu, Đà Nẵng",
        "67 Phan Chu Trinh, Nha Trang",
        "25 Nguyễn Văn Linh, Thanh Khê, Đà Nẵng",
        "101 Hai Bà Trưng, Ninh Kiều, Cần Thơ",
        "33 Láng Hạ, Đống Đa, Hà Nội",
    ]

    en_names = [
        "Johnathan Miller",
        "Emily Claire Watson",
        "Michael David Chen",
        "Sophia Martinez",
        "Daniel Robert Patel",
        "Olivia Grace Kim",
        "Alexander James Brooks",
        "Hannah Elizabeth Nguyen",
        "Benjamin Scott Taylor",
        "Chloe Marie Laurent",
        "Ethan Samuel Walker",
        "Natalie Rose Bennett",
        "Lucas Henry Anderson",
        "Victoria Lynn Foster",
        "Matthew Ryan Cooper",
    ]
    en_phones = [
        "+1 (415) 555-0192",
        "415-555-0148",
        "(212) 555-0183",
        "+44 20 7946 0958",
        "+65 8123 4567",
        "+1 650 555 0177",
        "312-555-0164",
        "(408) 555-0129",
        "+61 412 345 678",
        "+81 90 1234 5678",
        "206-555-0135",
        "(617) 555-0199",
        "+49 170 1234567",
        "512-555-0111",
        "(310) 555-0155",
    ]
    en_addresses = [
        "742 Evergreen Terrace, Austin, TX",
        "221B Baker Street, London, UK",
        "350 Fifth Avenue, New York, NY",
        "1600 Amphitheatre Pkwy, Mountain View, CA",
        "10 Downing Rd, Boston, MA",
        "500 Market Street, San Francisco, CA",
        "88 Marina Bay Link, Singapore",
        "401 Pine Street, Seattle, WA",
        "200 Clarendon St, Chicago, IL",
        "120 Collins Street, Melbourne, VIC",
        "77 Massachusetts Ave, Cambridge, MA",
        "901 Sunset Blvd, Los Angeles, CA",
        "15 King Street West, Toronto, ON",
        "600 Congress Ave, Austin, TX",
        "440 Terry Ave N, Seattle, WA",
    ]

    samples: list[SyntheticCVSample] = []

    for i in range(15):
        name = vn_names[i]
        phone = vn_phones[i]
        email = f"ungvien.vn{i + 1:02d}@gmail.com"
        url = (
            f"https://www.linkedin.com/in/ung-vien-{i + 1:02d}"
            if i % 2 == 0
            else f"github.com/vn-dev-{i + 1:02d}"
        )
        addr = vn_addresses[i]
        traps = [TECH_TRAPS[i % len(TECH_TRAPS)], "Node.js", "2021 - 2024", "GPA: 3.6/4.0"]

        if i % 3 == 0:
            header = f"{name} - CURRICULUM VITAE\nKỹ sư Phần mềm"
        elif i % 3 == 1:
            header = f"{name} - Backend Developer"
        else:
            header = f"Họ và tên: {name}\nVị trí ứng tuyển: Backend Developer"

        text = (
            f"{header}\n"
            f"SĐT: {phone} | Email: {email}\n"
            f"LinkedIn/GitHub: {url}\n"
            f"Địa chỉ: {addr}\n"
            f"Ngày sinh: 15/08/199{i % 10} | CCCD: 00109{i:07d}\n"
            f"KINH NGHIỆM LÀM VIỆC\n"
            f"- Kỹ sư Backend tại TechVN (2021 - 2024)\n"
            f"- Xây dựng API với {traps[0]}, Node.js, React.js, Python 3.13.\n"
            f"HỌC VẤN: Cử nhân CNTT, GPA: 3.6/4.0\n"
        )
        samples.append(
            SyntheticCVSample(
                sample_id=f"cv_vn_{i + 1:02d}",
                language="vi",
                text=text,
                pii_ground_truth={
                    "name": [name],
                    "phone": [phone],
                    "email": [email],
                    "url": [url],
                    "address": [addr],
                },
                traps=list(dict.fromkeys(traps + ["React.js", "Python 3.13"])),
            )
        )

    for i in range(15):
        name = en_names[i]
        phone = en_phones[i]
        email = f"candidate.en{i + 1:02d}@outlook.com"
        url = (
            f"https://github.com/en-engineer-{i + 1:02d}"
            if i % 2 == 0
            else f"www.linkedin.com/in/candidate-{i + 1:02d}"
        )
        addr = en_addresses[i]
        traps = ["Node.js", "Next.js", "ASP.NET", "2020-2023", "GPA: 3.6/4.0"]

        if i % 3 == 0:
            header = f"{name} - CURRICULUM VITAE\nSenior Software Engineer"
        elif i % 3 == 1:
            header = f"{name}\nSenior Software Engineer"
        else:
            header = f"Full Name: {name}\nRole: Machine Learning Engineer"

        text = (
            f"{header}\n"
            f"Phone: {phone} | Email: {email}\n"
            f"Portfolio: {url}\n"
            f"Address: {addr}\n"
            f"DOB: 199{i % 10}-04-20\n"
            f"WORK EXPERIENCE\n"
            f"- Senior Developer at CloudCorp (2020-2023)\n"
            f"- Built scalable services using Node.js, Next.js, and ASP.NET.\n"
            f"EDUCATION: B.S. in Computer Science, GPA: 3.6/4.0\n"
        )
        samples.append(
            SyntheticCVSample(
                sample_id=f"cv_en_{i + 1:02d}",
                language="en",
                text=text,
                pii_ground_truth={
                    "name": [name],
                    "phone": [phone],
                    "email": [email],
                    "url": [url],
                    "address": [addr],
                },
                traps=traps,
            )
        )

    return samples


def evaluate_pii() -> int:
    """Run PII anonymization evaluation across 30 synthetic CVs and verify zero log leakage."""
    log_stream = io.StringIO()
    handler = logging.StreamHandler(log_stream)
    handler.setLevel(logging.DEBUG)

    pii_logger = logging.getLogger("src.pii")
    prev_level = pii_logger.level
    pii_logger.setLevel(logging.DEBUG)
    pii_logger.addHandler(handler)

    samples = build_synthetic_dataset()
    categories = ("email", "phone", "url", "name", "address")
    totals = {cat: 0 for cat in categories}
    detected = {cat: 0 for cat in categories}

    total_traps = 0
    false_positives = 0
    all_raw_pii: list[str] = []

    try:
        for sample in samples:
            result = anonymize_text(sample.text)
            masked_lower = result.anonymized_text.lower()

            for cat in categories:
                for pii_val in sample.pii_ground_truth[cat]:
                    totals[cat] += 1
                    all_raw_pii.append(pii_val)
                    if pii_val.lower() not in masked_lower:
                        detected[cat] += 1

            for trap in sample.traps:
                total_traps += 1
                if trap not in result.anonymized_text:
                    false_positives += 1
    finally:
        pii_logger.removeHandler(handler)
        pii_logger.setLevel(prev_level)

    captured_logs = log_stream.getvalue()
    leaked_items = [
        pii_val for pii_val in all_raw_pii if pii_val.lower() in captured_logs.lower()
    ]

    overall_total = sum(totals.values())
    overall_detected = sum(detected.values())
    overall_recall = (overall_detected / overall_total) * 100.0 if overall_total else 0.0
    fp_rate = (false_positives / total_traps) * 100.0 if total_traps else 0.0

    print("\n=== ĐÁNH GIÁ PII RECALL TRÊN 30 MẪU CV (15 VI + 15 EN) ===")
    print(f"{'Loại PII':<12} | {'Đã che':>8} | {'Tổng mẫu':>8} | {'Recall':>9}")
    print("-" * 47)
    for cat in categories:
        recall = (detected[cat] / totals[cat]) * 100.0 if totals[cat] else 0.0
        print(f"{cat:<12} | {detected[cat]:>8} | {totals[cat]:>8} | {recall:>8.2f}%")
    print("-" * 47)
    print(f"{'TỔNG THỂ':<12} | {overall_detected:>8} | {overall_total:>8} | {overall_recall:>8.2f}%")

    print("\n=== KIỂM TRA BẪY KỸ THUẬT & AN TOÀN LOG ===")
    print(f"Tổng số bẫy kỹ thuật (Node.js, 2021 - 2024, ...) : {total_traps}")
    print(f"Số lần nhận diện nhầm (False Positive)           : {false_positives} ({fp_rate:.2f}%)")
    print(f"Số chuỗi PII gốc bị lọt ra logging               : {len(leaked_items)}")

    return 0 if (overall_recall == 100.0 and false_positives == 0 and len(leaked_items) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(evaluate_pii())
