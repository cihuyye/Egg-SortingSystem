"""
================================================================================
LOGIKA PENGAMBILAN KEPUTUSAN MUTU TELUR (SNI 3926:2023)
Acuan Standar: Standar Nasional Indonesia (SNI 3926:2023)
Parameter Evaluasi:
- Kondisi Fisik Kerabang (Keutuhan & Kebersihan via YOLOv8-seg)
- Geometri Dimensi & Egg Shape Index (ESI % via OpenCV)
- Estimasi Bobot Telur & Kategori Ukuran (Pasal 4.2 SNI 3926:2023)
Pemetaan Jalur Sistem Sortir (3 Jalur):
- Grade A = Mutu I SNI
- Grade B = Mutu II SNI
- Grade C = Reject (mencakup Mutu III SNI & telur retak/cacat berat)
================================================================================
"""

from typing import Any, Dict, Optional


def evaluate_final_grade(
    yolo_defect_class: str,
    yolo_confidence: float,
    shape_dict: Dict[str, Any],
    dirt_percentage: float = 0.0,
    **kwargs: Any
) -> Dict[str, Any]:
    """
    Logika Pengambilan Keputusan Akhir Mutu Telur Berdasarkan SNI 3926:2023.
    Mengintegrasikan hasil klasifikasi cacat permukaan cangkang (YOLOv8-seg)
    dengan pengukuran geometri bentuk dan estimasi bobot telur (OpenCV).

    Parameter Standar SNI 3926:2023 (Tabel 1: Kondisi Kerabang, Pasal 4.2: Bobot):
    - Grade A (Mutu I SNI):
      * Kerabang utuh, halus, dan bersih (YOLOv8: 'good')
      * Bentuk normal (Egg Shape Index 72% - 76%)
    - Grade B (Mutu II SNI):
      * Kerabang utuh, boleh sedikit bernoda (maks. 1/32 atau <= 3.125% luas permukaan,
        tidak ditemukan kotoran; YOLOv8: 'dirt')
      * Bentuk tetap Normal (Egg Shape Index 72% - 76%)
    - Grade C (Reject - Menggabungkan Mutu III SNI & Afkir/Tidak Utuh):
      * Kerabang retak / tidak utuh (YOLOv8: 'cracked')
      * ATAU Noda > 1/32 (> 3.125%, meliputi Mutu III SNI s/d 1/16 maupun > 1/16)
      * ATAU Bentuk abnormal (Egg Shape Index < 72% atau > 76%, kategori Mutu III SNI)
    """
    si = float(shape_dict.get("esi_percentage", 74.0))
    size_cat = str(shape_dict.get("size_category", "Sedang"))
    weight_g = float(shape_dict.get("estimated_weight_gram", 55.0))

    # ==========================================================================
    # ATURAN 1: EVALUASI GRADE C / REJECT (TIDAK UTUH & KATEGORI MUTU III SNI)
    # ==========================================================================
    # 1. Retak Cangkang (Cracked): Melanggar syarat keutuhan seluruh mutu SNI (wajib utuh)
    if yolo_defect_class == "cracked":
        return {
            "final_grade": "Grade C (Reject)",
            "grade_code": "REJECT",
            "yolo_primary_factor": f"Retak kerabang terdeteksi ({yolo_confidence:.1%})",
            "sorting_action": "Gate 3 / Reject Ejector: Alihkan ke wadah Grade C (Reject / Afkir)",
            "sni_action": "Tidak memenuhi syarat keutuhan kerabang SNI 3926:2023 Tabel 1 (Mutu I-III wajib utuh). Cacat retak rawan cemaran Salmonella spp. Alihkan ke jalur Grade C (Reject).",
            "reason": f"Kerabang telur retak (cracked) melanggar syarat keutuhan SNI 3926:2023 Tabel 1 (keyakinan YOLOv8: {yolo_confidence:.1%})",
            "standard_reference": "SNI 3926:2023 Tabel 1 (Kerabang: Tidak Utuh / Retak -> Grade C Reject)",
            "size_info": f"{size_cat} ({weight_g:.1f}g)"
        }

    # 2. Noda Melebihi Batas Mutu II (> 1/32 atau > 3.125%):
    #    - 3.125% < noda <= 6.25% (1/16) = banyak noda (Mutu III SNI -> masuk Grade C / Reject)
    #    - > 6.25% (> 1/16) = melampaui batas Mutu III SNI (-> Grade C / Reject)
    if dirt_percentage > 3.125:
        if dirt_percentage > 6.25:
            reason_txt = f"Noda kerabang {dirt_percentage:.1f}% melampaui batas maksimal SNI 3926:2023 Tabel 1 (> 1/16 atau > 6.25%)"
        else:
            reason_txt = f"Noda kerabang {dirt_percentage:.1f}% melebihi toleransi Mutu II 1/32 (masuk kategori Mutu III SNI <= 1/16 -> Grade C / Reject)"
        return {
            "final_grade": "Grade C (Reject)",
            "grade_code": "REJECT",
            "yolo_primary_factor": f"Noda kerabang {dirt_percentage:.1f}% (> 3.125% batas Mutu II)",
            "sorting_action": "Gate 3 / Reject Ejector: Alihkan ke wadah Grade C (Reject)",
            "sni_action": "Tidak memenuhi syarat Mutu I & II SNI 3926:2023 Tabel 1 (noda > 1/32 masuk Mutu III / Afkir). Dialihkan ke jalur Grade C (Reject).",
            "reason": reason_txt,
            "standard_reference": "SNI 3926:2023 Tabel 1 & Lampiran A.1.1.4.5 (Kebersihan Kerabang)",
            "size_info": f"{size_cat} ({weight_g:.1f}g)"
        }

    # 3. Bentuk Abnormal (SI < 72% atau > 76%):
    #    Dalam SNI 3926:2023 Tabel 1, Mutu I & II wajib Normal (SI 72-76), sedangkan Abnormal
    #    termasuk Mutu III -> pada proyek ini masuk Grade C (Reject).
    is_dirty = (yolo_defect_class == "dirt")
    is_abnormal_shape = (si < 72.0 or si > 76.0)

    if is_abnormal_shape:
        reasons = [f"Indeks bentuk {si:.1f}% di luar standar Normal SNI 72-76% (kategori Abnormal / Mutu III SNI -> dialihkan ke Grade C / Reject)"]
        if is_dirty:
            reasons.append("Terdapat noda ringan pada kerabang")
        return {
            "final_grade": "Grade C (Reject)",
            "grade_code": "REJECT",
            "yolo_primary_factor": f"Bentuk Abnormal (SI {si:.1f}%)" + (f" + Dirt ({yolo_confidence:.1%})" if is_dirty else ""),
            "sorting_action": "Gate 3 / Reject Ejector: Alihkan ke wadah Grade C (Reject)",
            "sni_action": "Bentuk telur abnormal (SI < 72% atau > 76%) termasuk kategori Mutu III pada SNI 3926:2023 Tabel 1. Pada sistem 3-jalur ini dialihkan ke Grade C (Reject).",
            "reason": "; ".join(reasons),
            "standard_reference": "SNI 3926:2023 Tabel 1 Poin 1.a (Bentuk Abnormal / Mutu III -> Grade C Reject)",
            "size_info": f"{size_cat} ({weight_g:.1f}g)"
        }

    # ==========================================================================
    # ATURAN 2: EVALUASI GRADE B / MUTU II (SEDIKIT NODA <= 1/32 & BENTUK NORMAL)
    # ==========================================================================
    if is_dirty:
        return {
            "final_grade": "Grade B (Mutu II)",
            "grade_code": "MUTU_II",
            "yolo_primary_factor": f"Kerabang: {yolo_defect_class} ({yolo_confidence:.1%})",
            "sorting_action": f"Gate 2: Alihkan ke jalur Grade B / Mutu II ({size_cat})",
            "sni_action": "Memenuhi syarat Mutu II SNI 3926:2023 Tabel 1 (kerabang utuh, bentuk Normal SI 72-76%, sedikit noda maksimal 1/32 luas permukaan tanpa kotoran). Gunakan pembersihan kering dan kemas sesuai Pasal 8-9.",
            "reason": f"Kerabang utuh dengan sedikit noda ringan (toleransi <= 1/32 SNI Tabel 1) dan bentuk Normal (SI {si:.1f}%)",
            "standard_reference": "SNI 3926:2023 Tabel 1 Syarat Mutu II",
            "size_info": f"{size_cat} ({weight_g:.1f}g)"
        }

    # ==========================================================================
    # ATURAN 3: EVALUASI GRADE A / MUTU I (UTUH, BERSIH, BENTUK NORMAL 72-76%)
    # ==========================================================================
    return {
        "final_grade": "Grade A (Mutu I)",
        "grade_code": "MUTU_I",
        "yolo_primary_factor": f"Kerabang utuh & bersih (YOLOv8: good {yolo_confidence:.1%})",
        "sorting_action": f"Gate 1: Kemas ke jalur Grade A / Mutu I ({size_cat})",
        "sni_action": "Memenuhi syarat Mutu I SNI 3926:2023 Tabel 1. Kemas agar tidak rusak selama penyimpanan/pengangkutan (Pasal 8), cantumkan 9 informasi wajib label (Pasal 9), dan simpan pada suhu ruang maks 30°C dengan kelembaban maks 90% (Pasal 10).",
        "reason": f"Kerabang utuh bersih, Shape Index Normal ({si:.1f}% dalam 72-76%), bobot {weight_g:.1f}g ({size_cat})",
        "standard_reference": "SNI 3926:2023 Tabel 1 Syarat Mutu I & Pasal 4.2",
        "size_info": f"{size_cat} ({weight_g:.1f}g)"
    }
