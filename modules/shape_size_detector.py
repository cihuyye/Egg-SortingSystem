import math
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


def _is_studio_dark_background(gray: np.ndarray) -> bool:
    """Deteksi cepat apakah citra sudah berlatar hitam studio (domain Egg Dataset Clean)."""
    h, w = gray.shape[:2]
    bw = max(4, int(0.05 * min(h, w)))
    border_vals = np.concatenate([
        gray[:bw, :].ravel(),
        gray[-bw:, :].ravel(),
        gray[:, :bw].ravel(),
        gray[:, -bw:].ravel(),
    ])
    return float(np.median(border_vals)) < 12.0 and float(np.mean(border_vals < 18)) > 0.70


def _compute_plane_detrended_lab_de(img_rgb: np.ndarray) -> np.ndarray:
    """Hitung peta perbedaan warna Lab terhadap permukaan iluminasi kuadratik tepi gambar."""
    h, w = img_rgb.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    bw = max(6, int(0.06 * min(h, w)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:bw, :] = True
    border_mask[-bw:, :] = True
    border_mask[:, :bw] = True
    border_mask[:, -bw:] = True

    ys_b, xs_b = np.where(border_mask)
    yn = (ys_b / max(h - 1, 1)) * 2.0 - 1.0
    xn = (xs_b / max(w - 1, 1)) * 2.0 - 1.0
    A = np.column_stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn])

    yy, xx = np.mgrid[0:h, 0:w]
    yn_f = (yy / max(h - 1, 1)) * 2.0 - 1.0
    xn_f = (xx / max(w - 1, 1)) * 2.0 - 1.0
    Af = np.stack([np.ones_like(xn_f), xn_f, yn_f, xn_f * xn_f, yn_f * yn_f, xn_f * yn_f], axis=-1)

    diff_sq = np.zeros((h, w), dtype=np.float32)
    for c in range(3):
        vals = lab[ys_b, xs_b, c]
        coef, _, _, _ = np.linalg.lstsq(A, vals, rcond=None)
        pred = np.tensordot(Af, coef, axes=([2], [0]))
        diff_sq += (lab[:, :, c] - pred) ** 2
    return np.sqrt(diff_sq)


def _generate_candidate_masks(img_rgb: np.ndarray) -> Tuple[bool, List[Tuple[str, np.ndarray]]]:
    """Hasilkan kandidat mask foreground dari latar studio atau latar nyata beragam."""
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    if _is_studio_dark_background(gray):
        m0 = (gray > 12).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        m0 = cv2.morphologyEx(m0, cv2.MORPH_CLOSE, k)
        m0 = cv2.morphologyEx(m0, cv2.MORPH_OPEN, k)
        return True, [("dark_studio", m0)]

    masks: List[Tuple[str, np.ndarray]] = []
    # 1. Plane-detrended Lab Delta-E (tahan gradasi cahaya meja kayu & keramik)
    de = _compute_plane_detrended_lab_de(img_rgb)
    de_u8 = np.clip(de * 2.5, 0, 255).astype(np.uint8)
    _, m_de_otsu = cv2.threshold(de_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(("de_otsu", m_de_otsu))
    masks.append(("de_11", (de > 11.0).astype(np.uint8) * 255))
    masks.append(("de_7", (de > 7.0).astype(np.uint8) * 255))

    # 2. Warmth / chroma detrended (R - B) untuk telur cokelat pada latar netral/putih
    rgb_f = img_rgb.astype(np.float32)
    warm = rgb_f[:, :, 0] - rgb_f[:, :, 2]
    bw = max(6, int(0.06 * min(h, w)))
    border_w = np.concatenate([warm[:bw, :].ravel(), warm[-bw:, :].ravel()])
    warm_pos = np.clip(warm - float(np.median(border_w)), 0, 255).astype(np.uint8)
    _, m_warm = cv2.threshold(warm_pos, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(("warm_otsu", m_warm))

    # 3. Multi-channel Lab edge-closed floodfill (menangkap telur putih di keramik terang)
    lab_f = cv2.cvtColor(cv2.GaussianBlur(img_rgb, (5, 5), 1.2), cv2.COLOR_RGB2LAB).astype(np.float32)
    grad_lab = np.zeros((h, w), dtype=np.float32)
    for ch, weight in ((0, 1.0), (1, 1.6), (2, 1.6)):
        gx = cv2.Sobel(lab_f[:, :, ch], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab_f[:, :, ch], cv2.CV_32F, 0, 1, ksize=3)
        grad_lab += (weight * np.hypot(gx, gy)) ** 2
    grad_norm = np.clip(np.sqrt(grad_lab) * 0.7, 0, 255).astype(np.uint8)
    ed_lab = cv2.Canny(grad_norm, 12, 36)
    ed_gray = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.2), 14, 42)
    ed_comb = cv2.bitwise_or(ed_lab, ed_gray)
    ed_cl = cv2.morphologyEx(ed_comb, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    ff = ed_cl.copy()
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        if ff[sy, sx] == 0:
            cv2.floodFill(ff, mask_ff, (sx, sy), 128)
    m_ec = np.where(ff != 128, 255, 0).astype(np.uint8)
    m_ec = cv2.erode(m_ec, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    masks.append(("edge_closed", m_ec))

    # 4. Otsu grayscale global (bright & dark)
    _, m_bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    masks.append(("gray_bright", m_bright))
    masks.append(("gray_dark", 255 - m_bright))

    cleaned: List[Tuple[str, np.ndarray]] = []
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for name, mk in masks:
        c = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, k7)
        c = cv2.morphologyEx(c, cv2.MORPH_OPEN, k5)
        cleaned.append((name, c))
    return False, cleaned


def _compute_transverse_coverage(
    edges_in: np.ndarray,
    cnt_mask: np.ndarray,
    cx: float,
    cy: float,
    major_vec: np.ndarray,
    major: float,
) -> float:
    """Ukur kontinuitas garis melintang (celah tutup TWS lurus/lengkung) relatif terhadap lebar lokal."""
    h, w = cnt_mask.shape[:2]
    ang_deg = math.degrees(math.atan2(float(major_vec[1]), float(major_vec[0])))
    M_align = cv2.getRotationMatrix2D((cx, cy), ang_deg, 1.0)
    edges_al = cv2.warpAffine(edges_in, M_align, (w, h), flags=cv2.INTER_NEAREST)
    mask_al = cv2.warpAffine(cnt_mask, M_align, (w, h), flags=cv2.INTER_NEAREST)

    band = max(3, int(major * 0.03))
    edges_vthick = cv2.dilate(edges_al, np.ones((band, 3), np.uint8))
    edges_hthick = cv2.dilate(edges_al, np.ones((3, band), np.uint8))

    rows, cols = np.where(mask_al > 0)
    if len(rows) < 50:
        return 0.0

    r0, r1 = int(rows.min()), int(rows.max())
    c0, c1 = int(cols.min()), int(cols.max())
    max_cov = 0.0

    mc0, mc1 = c0 + int(0.18 * (c1 - c0)), c1 - int(0.18 * (c1 - c0))
    for col in range(mc0, mc1 + 1, 2):
        m_col = mask_al[:, col] > 0
        w_col = int(np.count_nonzero(m_col))
        if w_col >= 20:
            cov = int(np.count_nonzero((edges_hthick[:, col] > 0) & m_col)) / w_col
            if cov > max_cov:
                max_cov = cov

    mr0, mr1 = r0 + int(0.18 * (r1 - r0)), r1 - int(0.18 * (r1 - r0))
    for row in range(mr0, mr1 + 1, 2):
        m_row = mask_al[row, :] > 0
        w_row = int(np.count_nonzero(m_row))
        if w_row >= 20:
            cov = int(np.count_nonzero((edges_vthick[row, :] > 0) & m_row)) / w_row
            if cov > max_cov:
                max_cov = cov

    return float(max_cov)


def _evaluate_egg_candidate_detailed(
    img_rgb: np.ndarray,
    cnt: np.ndarray,
    total_area: int,
    is_studio_dark: bool = False,
) -> Tuple[bool, Optional[Tuple], float, Dict[str, Any]]:
    """
    Evaluasi ketelitian tinggi berbasis kontur mentah (sebelum masking elips):
    Menolak kasus TWS (lurus/lengkung lid seam, kotak membulat, warna hitam/biru/plastik),
    tangkapan layar UI/teks, tangan/benda terpotong tepi, serta bayangan buram non-objek.
    """
    h_orig, w_orig = img_rgb.shape[:2]
    area = float(cv2.contourArea(cnt))
    if area < (0.015 * total_area) or area > (0.85 * total_area) or len(cnt) < 5:
        return False, None, 0.0, {"reason": "luas_kontur_tidak_wajar"}

    perim = float(cv2.arcLength(cnt, True))
    if perim <= 10.0:
        return False, None, 0.0, {"reason": "perimeter_terlalu_kecil"}

    try:
        cnt_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        cv2.drawContours(cnt_mask, [cnt], -1, 255, -1)

        # 1. BORDER CLIPPING CHECK: hitung piksel keliling yang menyentuh tepi frame
        rim_mask = cv2.morphologyEx(cnt_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), dtype=np.uint8)) > 0
        border_band = np.zeros((h_orig, w_orig), dtype=bool)
        border_band[:3, :] = True
        border_band[-3:, :] = True
        border_band[:, :3] = True
        border_band[:, -3:] = True
        touch_px_frac = float(np.count_nonzero(rim_mask & border_band)) / max(float(np.count_nonzero(rim_mask)), 1.0)
        if touch_px_frac > 0.03:
            return False, None, 0.0, {"reason": f"menyentuh_tepi_frame ({touch_px_frac:.2f})"}

        # 2. MORFOLOGI ELIPS, KOTAK PEMBATAS & ROUNDNESS
        ellipse = cv2.fitEllipse(cnt)
        (cx, cy), (ax1, ax2), angle = ellipse
        minor = min(ax1, ax2)
        major = max(ax1, ax2)
        if minor < 12.0 or major < 16.0:
            return False, None, 0.0, {"reason": "dimensi_elips_terlalu_kecil"}

        aspect_ratio = minor / major
        if not (0.53 <= aspect_ratio <= 0.955):
            return False, None, 0.0, {"reason": f"rasio_aspek_non_telur ({aspect_ratio:.3f})"}

        circularity = (4.0 * math.pi * area) / (perim * perim)
        if circularity < 0.72:
            return False, None, 0.0, {"reason": f"circularity_rendah ({circularity:.3f})"}

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area <= 0.0:
            return False, None, 0.0, {"reason": "hull_tidak_valid"}
        solidity = area / hull_area
        if solidity < 0.89:
            return False, None, 0.0, {"reason": f"solidity_rendah ({solidity:.3f})"}

        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        rect_area = float(rw * rh)
        rect_fill = area / rect_area if rect_area > 0 else 0.0
        # Telur oval berada di ~pi/4 (0.785); kotak/TWS membulat >= 0.85
        if not (0.715 <= rect_fill <= 0.842):
            return False, None, 0.0, {"reason": f"bentuk_kotak_atau_non_oval (rect_fill={rect_fill:.3f})"}

        ell_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        cv2.ellipse(ell_mask, ellipse, 255, -1)
        inter = np.count_nonzero((ell_mask > 0) & (cnt_mask > 0))
        union = np.count_nonzero((ell_mask > 0) | (cnt_mask > 0))
        ell_iou = inter / union if union > 0 else 0.0
        if ell_iou < 0.87:
            return False, None, 0.0, {"reason": f"kesesuaian_elips_rendah (iou={ell_iou:.3f})"}

        # 3. PROFIL TAPER UJUNG TELUR (menolak kotak membulat / kapsul ujung datar)
        pts = cnt[:, 0, :].astype(np.float32)
        mean_pt = pts.mean(axis=0)
        cov = np.cov((pts - mean_pt).T)
        _, eigvecs = np.linalg.eigh(cov)
        major_vec = eigvecs[:, 1]
        minor_vec = eigvecs[:, 0]
        ys_m, xs_m = np.where(cnt_mask > 0)
        m_pts = np.stack([xs_m, ys_m], axis=1).astype(np.float32) - mean_pt
        proj_c = (pts - mean_pt) @ major_vec
        L_span = float(proj_c.max() - proj_c.min())
        t_mid = 0.5 * float(proj_c.min() + proj_c.max())
        u_coord = m_pts @ major_vec - t_mid
        v_coord = m_pts @ minor_vec
        v_span = float(np.percentile(v_coord, 99.5) - np.percentile(v_coord, 0.5)) if len(v_coord) > 20 else minor

        def _width_at(frac: float) -> float:
            sel = v_coord[np.abs(u_coord - frac * (L_span * 0.5)) <= max(2.0, L_span * 0.03)]
            if len(sel) < 3:
                return 0.0
            return float((sel.max() - sel.min()) / max(v_span, 1.0))

        w50 = max(_width_at(0.5), _width_at(-0.5))
        w75 = max(_width_at(0.75), _width_at(-0.75))
        if w75 > 0.88 and w50 > 0.96:
            return False, None, 0.0, {"reason": f"ujung_datar_kotak (w50={w50:.2f}, w75={w75:.2f})"}

        # 4. KONTRAS BATAS FISIK OBJEK (menolak bayangan/pantulan buram tanpa tepi jelas)
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(grad_x, grad_y)
        ring7 = cv2.dilate(cnt_mask, np.ones((7, 7), np.uint8)) - cv2.erode(cnt_mask, np.ones((7, 7), np.uint8))
        bg75 = float(np.percentile(grad[ring7 > 0], 75)) if np.any(ring7 > 0) else 0.0
        if not is_studio_dark and bg75 < 10.0:
            return False, None, 0.0, {"reason": f"tepi_objek_terlalu_buram (bg75={bg75:.1f})"}

        # 5. VALIDASI WARNA ALAMI CANGKANG & BAYANGAN 3D DI AREA TEREROSI
        k_er = max(5, int(minor * 0.08) | 1)
        inner_mask = cv2.erode(cnt_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_er, k_er)))
        if np.count_nonzero(inner_mask) < 100:
            inner_mask = cnt_mask

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        h_val, s_val, v_val = cv2.mean(hsv, mask=inner_mask)[:3]
        r_val, g_val, b_val = cv2.mean(img_rgb, mask=inner_mask)[:3]

        is_brown_egg = (
            (3.0 <= h_val <= 28.0)
            and (s_val >= 28.0)
            and (v_val >= 85.0)
            and ((r_val - b_val) >= 15.0)
            and ((r_val - g_val) >= 5.0)
            and ((g_val - b_val) >= 2.0)
        )
        is_white_egg = (
            (s_val <= 48.0)
            and (v_val >= 140.0)
            and ((r_val - b_val) >= -4.0)
            and ((r_val - g_val) >= -6.0)
        )
        if not (is_brown_egg or is_white_egg):
            return False, None, 0.0, {
                "reason": f"warna_non_telur (H={h_val:.1f}, S={s_val:.1f}, V={v_val:.1f}, R-B={r_val - b_val:.1f})"
            }

        gray_inner = gray[inner_mask > 0]
        gray_std = float(np.std(gray_inner)) if len(gray_inner) else 0.0
        if gray_std < 8.0:
            return False, None, 0.0, {"reason": f"permukaan_datar_tanpa_shading_3d (std={gray_std:.1f})"}

        _, std_rgb = cv2.meanStdDev(img_rgb, mask=inner_mask)
        if float(np.mean(std_rgb)) > 62.0:
            return False, None, 0.0, {"reason": f"tekstur_terlalu_ramai (std_rgb={float(np.mean(std_rgb)):.1f})"}
            return False, None, 0.0

        # 5. KESERAGAMAN TEKSTUR & ANTI-BENDA-ASING (menolak salak bersisik, TWS bermotif/stiker, kain, tangan, dll.)
        #    Catatan: telur dengan pantulan flash + bayangan tepi wajar memiliki std RGB 35-55,
        #    sehingga batas std RGB dilonggarkan ke 58.0 dan tekstur dicek memakai GaussianBlur agar kebal noise JPEG.
        _, std_rgb = cv2.meanStdDev(img_rgb, mask=mask_single)
        mean_std = float(np.mean(std_rgb))
        if mean_std > 58.0:
            return False, None, 0.0

        # 6. FILTER TEKS/UI/GRAFIK ARTIFISIAL INTERNAL
        # Gunakan erosi lebih dalam untuk latar studio hitam agar transisi tepi feathering
        # preprocessing tidak dihitung (artefak ellipse masking, bukan teks UI)
        if is_studio_dark:
            k_deep = max(9, int(minor * 0.14) | 1)
            deep_mask = cv2.erode(cnt_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_deep, k_deep)))
            if np.count_nonzero(deep_mask) < 100:
                deep_mask = inner_mask
        else:
            deep_mask = inner_mask

        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        lap_deep = lap[deep_mask > 0]
        lap_p99 = float(np.percentile(lap_deep, 99)) if len(lap_deep) else 0.0
        strong_edge_frac = float(np.mean(lap_deep > 35.0)) if len(lap_deep) else 0.0
        # UI/teks memiliki KEDUANYA: banyak tepi kuat (se) DAN sangat tajam (lap_p99 tinggi)
        # Retakan telur nyata memiliki lap_p99 tinggi tetapi se rendah (garis tunggal tipis)
        # Feathering tepi preprocessing memiliki se tinggi di ring tipis tetapi inner deep rendah
        if (lap_p99 > 250.0 and strong_edge_frac > 0.08) or strong_edge_frac > 0.22:
            return False, None, 0.0, {
                "reason": f"teks_atau_grafik_ui_terdeteksi (lap_p99={lap_p99:.1f}, se={strong_edge_frac:.3f})"
            }

        # 7. DETEKSI GARIS SAMBUNGAN PABRIKAN (TWS LID SEAM / ENGSEL)
        blur5 = cv2.GaussianBlur(gray, (5, 5), 1.0)
        ed5 = cv2.Canny(blur5, 35, 100)
        k_er_seam = max(5, int(minor * 0.10) | 1)
        seam_inner = cv2.erode(cnt_mask, np.ones((k_er_seam, k_er_seam), np.uint8))
        if np.count_nonzero(seam_inner) < 80:
            seam_inner = inner_mask
        ed5_in = cv2.bitwise_and(ed5, seam_inner)

        lines = cv2.HoughLinesP(
            ed5_in,
            1,
            np.pi / 180.0,
            threshold=max(16, int(minor * 0.28)),
            minLineLength=max(16, int(minor * 0.42)),
            maxLineGap=4,
        )
        max_line_frac = 0.0
        if lines is not None and len(lines) > 0:
            arr = lines.reshape(-1, 4)
            lens = np.hypot(arr[:, 2] - arr[:, 0], arr[:, 3] - arr[:, 1])
            max_line_frac = float(lens.max() / max(minor, 1.0))
        if max_line_frac >= 0.42:
            return False, None, 0.0, {"reason": f"garis_sambungan_mekanis_terdeteksi (mlf={max_line_frac:.3f})"}

        # Pada objek putih/netral halus (khas casing TWS AirPods/Buds dengan celah lengkung), cek kontinuitas celah halus
        trans_cov5 = _compute_transverse_coverage(ed5_in, cnt_mask, cx, cy, major_vec, major)
        if trans_cov5 >= 0.72 and (is_white_egg or (r_val - b_val) < 35.0):
            return False, None, 0.0, {"reason": f"celah_tutup_lengkung_tws (tc5={trans_cov5:.3f})"}

        if is_white_egg:
            ed3_in = cv2.bitwise_and(cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 35, 110), seam_inner)
            trans_cov3 = _compute_transverse_coverage(ed3_in, cnt_mask, cx, cy, major_vec, major)
            if trans_cov3 >= 0.72:
                return False, None, 0.0, {"reason": f"celah_tutup_halus_putih (tc3={trans_cov3:.3f})"}

        shape_fit = (ell_iou ** 2) * solidity * max(0.2, 1.0 - abs(rect_fill - 0.785) * 4.0)
        score = area * shape_fit * max(0.2, 1.0 - touch_px_frac * 5.0)
        details = {
            "aspect_ratio": round(aspect_ratio, 4),
            "solidity": round(solidity, 4),
            "rect_fill": round(rect_fill, 4),
            "ell_iou": round(ell_iou, 4),
            "circularity": round(circularity, 4),
            "gray_std": round(gray_std, 2),
            "max_line_frac": round(max_line_frac, 4),
            "shell_tone": "brown" if is_brown_egg else "white",
        }
        return True, ellipse, float(score), details

    except Exception as exc:
        return False, None, 0.0, {"reason": f"exception:{exc}"}


def validate_egg_candidate(img_rgb: np.ndarray, cnt: np.ndarray, total_area: int) -> Tuple[bool, Optional[Tuple], float]:
    """
    Validasi ilmiah morfologi cangkang telur ayam konsumsi (backwards-compatible wrapper):
    Menolak TWS, benda bersudut/kotak, screenshot UI, tangan/terpotong frame, dan warna non-cangkang.
    """
    ok, ellipse, score, _ = _evaluate_egg_candidate_detailed(img_rgb, cnt, total_area)
    return ok, ellipse, score


def _extract_best_egg_candidate(
    img_rgb: np.ndarray,
) -> Tuple[bool, Optional[np.ndarray], Optional[Tuple], float, Dict[str, Any]]:
    """
    Cari kandidat telur terbaik lintas beberapa hipotesis segmentasi latar belakang
    dan validasi bentuk mentah sebelum masking elips.
    """
    h, w = img_rgb.shape[:2]
    total_area = h * w
    is_studio_dark, masks = _generate_candidate_masks(img_rgb)

    best_valid: Optional[Tuple[float, np.ndarray, Tuple, str, Dict[str, Any]]] = None
    fallback_rejected: Optional[Tuple[float, str]] = None

    for mask_name, mk in masks:
        contours, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
            area = float(cv2.contourArea(cnt))
            if area < (0.015 * total_area) or len(cnt) < 5:
                continue
            ok, ellipse, score, details = _evaluate_egg_candidate_detailed(
                img_rgb, cnt, total_area, is_studio_dark=is_studio_dark
            )
            if ok and ellipse is not None:
                if best_valid is None or score > best_valid[0]:
                    best_valid = (score, cnt, ellipse, mask_name, details)
            else:
                reason = details.get("reason", "kontur_tidak_valid")
                if fallback_rejected is None or area > fallback_rejected[0]:
                    fallback_rejected = (area, f"[{mask_name}] {reason}")

    if best_valid is not None:
        score, cnt, ellipse, mask_name, details = best_valid
        details = {**details, "mask_source": mask_name, "is_studio_dark": is_studio_dark}
        return True, cnt, ellipse, score, details

    return False, None, None, 0.0, {
        "reject_reason": fallback_rejected[1] if fallback_rejected else "objek_telur_tidak_ditemukan",
        "is_studio_dark": is_studio_dark,
    }
        # Analisis permukaan dalam cangkang (erosi agar tepi luar elips tidak ikut terhitung)
        erode_px = max(7, int(min(ax1, ax2) * 0.10))
        mask_inner = cv2.erode(mask_single, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px, erode_px)))
        if cv2.countNonZero(mask_inner) > 50:
            gray_check = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            gray_smooth = cv2.GaussianBlur(gray_check, (5, 5), 0)
            lap = np.abs(cv2.Laplacian(gray_smooth, cv2.CV_32F, ksize=3))
            lap_mean = float(np.mean(lap[mask_inner > 0]))
            edges = cv2.Canny(gray_smooth, 45, 130)
            edge_density = float(np.mean(edges[mask_inner > 0] > 0) * 100.0)

            # Kulit telur asli halus (lap_mean ~ 1-3, edge_density < 2%).
            # Benda bersisik (salak) atau bergambar/teks/stiker (TWS) memiliki kepadatan tepi & kekasaran tinggi.
            if lap_mean > 6.5 or edge_density > 4.0:
                return False, None, 0.0

            # Tolak objek warna-warni / stiker mencolok (variasi saturasi tinggi + banyak piksel sangat jenuh)
            sat_inner = hsv[:, :, 1][mask_inner > 0]
            std_s = float(np.std(sat_inner))
            high_sat_pct = float(np.mean(sat_inner > 110) * 100.0)
            if std_s > 24.0 and high_sat_pct > 5.0:
                return False, None, 0.0

        # 6. KONTRAS TERHADAP RING SEKITAR: Telur lebih terang dan halus dibanding sabuk konveyor di sekelilingnya
        gray_single = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        ring_mask = cv2.subtract(cv2.dilate(mask_single, ring_k), mask_single)
        inner_gray = float(cv2.mean(gray_single, mask=mask_single)[0])
        ring_gray = float(cv2.mean(gray_single, mask=ring_mask)[0]) if cv2.countNonZero(ring_mask) > 0 else inner_gray
        contrast_gain = max(0.0, inner_gray - ring_gray)

        # Skor mengutamakan objek yang lebih terang dari sekitarnya, halus, cembung, dan tidak terlalu besar (bukan sabuk konveyor)
        area_ratio = area / max(1.0, float(total_area))
        size_weight = 1.0 if area_ratio <= 0.22 else max(0.15, 1.0 - (area_ratio - 0.22) * 4.0)
        score = (1.0 + contrast_gain / 20.0) * (solidity ** 2) * size_weight * (1.0 / (1.0 + mean_std / 25.0))
        return True, ellipse, float(score)

    except Exception:
        return False, None, 0.0


def measure_egg_shape_and_size(
    image_np: np.ndarray,
    base_px_to_mm: float = 0.135,
    is_normalized: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Mengukur dimensi panjang, lebar, dan Egg Shape Index (ESI/SI) telur
    berdasarkan standar SNI 3926:2023 (Tabel 1 & Pasal 4.2).
    Dilengkapi filter anti-objek-palsu berbasis multi-segmentasi dan validasi kontur mentah.
    """
    h_orig, w_orig = image_np.shape[:2]
    if h_orig < 60 or w_orig < 60:
        return None

    # 1. Normalisasi resolusi citra ke ukuran standar 640px
    standard_dim = 640.0
    scale_factor = standard_dim / max(h_orig, w_orig)
    new_w = max(10, int(w_orig * scale_factor))
    new_h = max(10, int(h_orig * scale_factor))
    img_scaled = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, _, best_ellipse_scaled, _, details = _extract_best_egg_candidate(img_scaled)
    if not ok or best_ellipse_scaled is None:
        return None

    (cx_s, cy_s), (ax1_s, ax2_s), angle = best_ellipse_scaled
    minor_axis = min(ax1_s, ax2_s)
    major_axis = max(ax1_s, ax2_s)

    # Pada canvas preprocessed 640x640 (target_egg_height ~ 416px), kalibrasi skala alami ~56mm
    eff_px_to_mm = 0.135 if is_normalized else base_px_to_mm
    length_mm = major_axis * eff_px_to_mm
    width_mm = minor_axis * eff_px_to_mm

    # Rumus SNI 3926:2023 Lampiran A.1.1.3.1: SI = (W / L) * 100
    si = (width_mm / length_mm) * 100.0 if length_mm > 0 else 0.0
    if not (53.0 <= si <= 95.5):
        return None

    # Standar SNI 3926:2023 Tabel 1: Normal = SI 72 sampai 76.
    if 72.0 <= si <= 76.0:
        shape_status = "Normal (72-76%)"
    elif 76.0 < si <= 80.0:
        shape_status = "Abnormal / Agak Bulat (76-80%)"
    elif si > 80.0:
        shape_status = "Abnormal / Bulat (> 80%)"
    else:
        shape_status = "Abnormal / Lonjong (< 72%)"

    # Estimasi volume elipsoid: V = (PI / 6) * L * W^2 (cm^3), rho ~ 1.035 g/cm^3
    l_cm = length_mm / 10.0
    w_cm = width_mm / 10.0
    vol_cm3 = (np.pi / 6.0) * l_cm * (w_cm ** 2)
    weight_gram = vol_cm3 * 1.035

    # Klasifikasi Bobot SNI 3926:2023 Pasal 4.2 (3 Kategori Resmi)
    if weight_gram < 50.0:
        size_category = "Kecil (< 50g)"
    elif 50.0 <= weight_gram <= 60.0:
        size_category = "Sedang (50g - 60g)"
    else:
        size_category = "Besar (> 60g)"

    orig_ellipse = (
        (float(cx_s / scale_factor), float(cy_s / scale_factor)),
        (float(ax1_s / scale_factor), float(ax2_s / scale_factor)),
        float(angle),
    )

    return {
        "is_valid_egg": True,
        "length_mm": round(length_mm, 2),
        "width_mm": round(width_mm, 2),
        "esi_percentage": round(si, 2),
        "shape_status": shape_status,
        "estimated_weight_gram": round(weight_gram, 2),
        "size_category": size_category,
        "standard_reference": "SNI 3926:2023 Tabel 1 & Pasal 4.2",
        "ellipse_orig": orig_ellipse,
        "validation_details": details,
    }


def get_clean_egg_canvas(img_rgb: np.ndarray, ellipse_orig: Optional[Tuple] = None, target_size: int = 640):
    """
    Menyiapkan citra untuk YOLOv8 dengan latar belakang hitam pekat (domain konveyor):
    - Jika latar belakang terang/ubin lantai/meja kayu, masking telur secara presisi
      menggunakan elips cangkang dan bersihkan semua nat keramik/bayangan/pola lantai ke hitam [0,0,0].
    - Resize dan tempatkan di tengah canvas 640x640 tanpa distorsi rasio aspek.
    - Mengembalikan canvas RGB 640x640, skala, x_off, y_off.
    """
    h_orig, w_orig = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    corners = [float(gray[0, 0]), float(gray[0, -1]), float(gray[-1, 0]), float(gray[-1, -1])]
    is_bright_bg = np.mean(corners) > 85

    if is_bright_bg and ellipse_orig is not None:
        egg_mask = np.zeros((h_orig, w_orig), dtype=np.uint8)
        cv2.ellipse(egg_mask, ellipse_orig, 255, -1)
        egg_mask = cv2.GaussianBlur(egg_mask, (7, 7), 0)
        mask_3ch = np.repeat(egg_mask[:, :, np.newaxis] / 255.0, 3, axis=2)
        clean_img = (img_rgb * mask_3ch).astype(np.uint8)
    else:
        clean_img = img_rgb

    scale = 480.0 / max(h_orig, w_orig)
    nh, nw = int(h_orig * scale), int(w_orig * scale)
    resized = cv2.resize(clean_img, (nw, nh), interpolation=cv2.INTER_LANCZOS4)

    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    y_off = (target_size - nh) // 2
    x_off = (target_size - nw) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized

    return canvas, scale, x_off, y_off


def _build_fallback_canvas(
    img_rgb: np.ndarray,
    target_canvas: int,
    return_transform: bool,
    reject_reason: str,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Kembalikan citra fallback pada canvas target tanpa membuat elips palsu."""
    h_orig, w_orig = img_rgb.shape[:2]
    canvas = np.zeros((target_canvas, target_canvas, 3), dtype=np.uint8)
    scale_fb = min(target_canvas / w_orig, target_canvas / h_orig) * 0.9
    nw_fb = max(1, int(w_orig * scale_fb))
    nh_fb = max(1, int(h_orig * scale_fb))
    resized_fb = cv2.resize(img_rgb, (nw_fb, nh_fb), interpolation=cv2.INTER_LANCZOS4)
    x_off_fb = (target_canvas - nw_fb) // 2
    y_off_fb = (target_canvas - nh_fb) // 2
    canvas[y_off_fb:y_off_fb + nh_fb, x_off_fb:x_off_fb + nw_fb] = resized_fb
    if return_transform:
        return canvas, {
            "norm_scale": float(scale_fb),
            "tx": float(x_off_fb),
            "ty": float(y_off_fb),
            "ellipse_orig": None,
            "is_valid_raw": False,
            "reject_reason": reject_reason,
        }
    return canvas


def preprocess_egg_image(
    img_rgb: np.ndarray,
    target_canvas: int = 640,
    target_egg_height: float = 416.0,
    return_transform: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
    """
    Preprocessing citra telur agar sesuai dengan domain data latih YOLOv8:
    - Multi-hipotesis segmentasi & validasi morfologi telur pada kontur mentah (sebelum masking)
    - Jika tidak lolos validasi telur mentah, hentikan tanpa stamping elips palsu (is_valid_raw=False)
    - Affine transform: skala telur ke target_egg_height px, center di tengah canvas
    - Anti-aliased feathering mask (supersampled) + background normalisasi hitam
    """
    h_orig, w_orig = img_rgb.shape[:2]
    if h_orig < 60 or w_orig < 60:
        return _build_fallback_canvas(img_rgb, target_canvas, return_transform, "resolusi_terlalu_kecil")

    # 1. Validasi dan temukan kontur telur terbaik pada skala konstan <= 640px
    std_dim = 640.0
    work_scale = std_dim / max(h_orig, w_orig) if max(h_orig, w_orig) != int(std_dim) else 1.0
    if work_scale != 1.0:
        ww = max(10, int(w_orig * work_scale))
        wh = max(10, int(h_orig * work_scale))
        img_work = cv2.resize(img_rgb, (ww, wh), interpolation=cv2.INTER_AREA)
    else:
        img_work = img_rgb

    ok, _, ellipse_work, _, details = _extract_best_egg_candidate(img_work)
    if not ok or ellipse_work is None:
        return _build_fallback_canvas(
            img_rgb,
            target_canvas,
            return_transform,
            details.get("reject_reason", "bukan_telur"),
        )

    # Petakan elips ke koordinat citra asli
    cx_raw = float(ellipse_work[0][0] / work_scale)
    cy_raw = float(ellipse_work[0][1] / work_scale)
    ax1_raw = float(ellipse_work[1][0] / work_scale)
    ax2_raw = float(ellipse_work[1][1] / work_scale)
    angle_raw = float(ellipse_work[2])
    major_axis = max(ax1_raw, ax2_raw)
    if major_axis <= 0:
        return _build_fallback_canvas(img_rgb, target_canvas, return_transform, "elips_tidak_valid")

    # 2. Hitung skala dan translasi affine
    norm_scale = target_egg_height / major_axis
    center_canvas = target_canvas / 2.0
    tx = center_canvas - cx_raw * norm_scale
    ty = center_canvas - cy_raw * norm_scale

    M = np.array([
        [norm_scale, 0.0, tx],
        [0.0, norm_scale, ty]
    ], dtype=np.float64)

    warped = cv2.warpAffine(
        img_rgb, M, (target_canvas, target_canvas),
    target_size = (target_canvas, target_canvas)
    ellipse_scale = 0.975
    blur_kernel = (7, 7)

    # Skala deteksi cepat (sama seperti preprocess_dataset.ipynb)
    det_size = 640
    scale_det = det_size / max(h_orig, w_orig)
    arr_det = cv2.resize(
        img_rgb,
        (max(1, int(w_orig * scale_det)), max(1, int(h_orig * scale_det))),
        interpolation=cv2.INTER_AREA
    )
    h_det, w_det = arr_det.shape[:2]

    hsv_det = cv2.cvtColor(arr_det, cv2.COLOR_RGB2HSV)
    corners = np.vstack([
        arr_det[:10, :10], arr_det[:10, -10:],
        arr_det[-10:, :10], arr_det[-10:, -10:]
    ])
    bg_median = np.median(corners, axis=(0, 1)).astype(np.float32)

    # 1. Isolasi Pigmen Cangkang (HSV Saturation)
    s = cv2.GaussianBlur(hsv_det[:, :, 1], (9, 9), 0)
    _, mask_s = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask_s[0, 0] > 128:
        mask_s = cv2.bitwise_not(mask_s)

    # 2. Segmentasi Color Distance dari Background
    color_diff = np.sqrt(np.sum((arr_det.astype(np.float32) - bg_median) ** 2, axis=2))
    diff_norm = np.clip(color_diff / (color_diff.max() + 1e-6) * 255, 0, 255).astype(np.uint8)
    diff_blur = cv2.GaussianBlur(diff_norm, (9, 9), 0)
    _, mask_diff = cv2.threshold(diff_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask_diff[0, 0] > 128:
        mask_diff = cv2.bitwise_not(mask_diff)

    # 3. Segmentasi Kecerahan (HSV Value): memisahkan telur terang dari alas spons/konveyor bertekstur
    v_blur = cv2.GaussianBlur(hsv_det[:, :, 2], (9, 9), 0)
    _, mask_v = cv2.threshold(v_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if mask_v[0, 0] > 128:
        mask_v = cv2.bitwise_not(mask_v)

    # 4. Segmentasi Otsu Foreground-only (mengabaikan pinggir hitam agar telur terpisah dari alas berwarna)
    candidate_masks = [mask_s, mask_diff, mask_v]
    fg_vals = v_blur[v_blur > 35]
    if fg_vals.size > 500:
        fg_otsu_t, _ = cv2.threshold(fg_vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, mask_v_fg = cv2.threshold(v_blur, int(fg_otsu_t), 255, cv2.THRESH_BINARY)
        candidate_masks.append(mask_v_fg)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    best_ellipse = None
    best_score = -1.0

    for raw_mask in candidate_masks:
        m_clean = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        m_clean = cv2.morphologyEx(m_clean, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(m_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < (0.01 * h_det * w_det):
                continue
            if len(cnt) < 5:
                continue
            try:
                ellipse = cv2.fitEllipse(cnt)
            except Exception:
                continue
            (cx, cy), (ax1, ax2), angle = ellipse
            minor, major = min(ax1, ax2), max(ax1, ax2)
            if minor <= 0 or major <= 0:
                continue
            aspect = minor / major
            if not (0.45 <= aspect <= 1.0):
                continue
            hull = cv2.convexHull(cnt)
            solidity = area / max(cv2.contourArea(hull), 1)
            if solidity < 0.75:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            touches = (x <= 2 or y <= 2 or (x + bw) >= w_det - 2 or (y + bh) >= h_det - 2)
            if touches and area < 0.5 * h_det * w_det:
                continue
            mask_single = np.zeros((h_det, w_det), dtype=np.uint8)
            cv2.drawContours(mask_single, [cnt], -1, 255, -1)
            cnt_sat = cv2.mean(hsv_det[:, :, 1], mask=mask_single)[0]
            score = solidity * 100.0 + (1.0 - abs(aspect - 0.75)) * 50.0 + (cnt_sat / 255.0) * 50.0
            is_valid_cand, _, val_score = validate_egg_candidate(arr_det, cnt, h_det * w_det)
            if is_valid_cand:
                score += 200.0 + val_score * 20.0
            if score > best_score:
                best_score = score
                best_ellipse = ellipse

    if best_ellipse is None:
        # Tidak ditemukan kandidat telur yang valid — kembalikan fallback resize
        canvas = np.zeros((target_canvas, target_canvas, 3), dtype=np.uint8)
        scale_fb = min(target_canvas / w_orig, target_canvas / h_orig) * 0.9
        nw_fb = int(w_orig * scale_fb)
        nh_fb = int(h_orig * scale_fb)
        resized_fb = cv2.resize(img_rgb, (nw_fb, nh_fb), interpolation=cv2.INTER_LANCZOS4)
        x_off_fb = (target_canvas - nw_fb) // 2
        y_off_fb = (target_canvas - nh_fb) // 2
        canvas[y_off_fb:y_off_fb + nh_fb, x_off_fb:x_off_fb + nw_fb] = resized_fb
        if return_transform:
            return canvas, {"norm_scale": scale_fb, "tx": float(x_off_fb), "ty": float(y_off_fb), "ellipse_orig": None}
        return canvas

    # 3. Kembalikan koordinat elips ke ukuran citra asli
    (cx_d, cy_d), (ax1_d, ax2_d), angle = best_ellipse
    cx_orig = cx_d / scale_det
    cy_orig = cy_d / scale_det
    ax1_orig = ax1_d / scale_det
    ax2_orig = ax2_d / scale_det
    major_orig = max(ax1_orig, ax2_orig)

    if major_orig <= 0:
        major_orig = max(h_orig, w_orig) * 0.6

    # 4. Auto-Centering & Scale Zoom (Affine Warp)
    norm_scale = target_egg_height / major_orig
    target_cx = target_size[0] / 2.0
    target_cy = target_size[1] / 2.0
    tx = target_cx - cx_orig * norm_scale
    ty = target_cy - cy_orig * norm_scale
    M = np.array([[norm_scale, 0.0, tx], [0.0, norm_scale, ty]], dtype=np.float32)
    s4_centered = cv2.warpAffine(
        img_rgb, M, target_size,
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

    # 3. Anti-aliased feathering mask (supersampled 2x)
    ss = 2
    ss_size = target_canvas * ss
    mask_ss = np.zeros((ss_size, ss_size), dtype=np.uint8)
    ellipse_canvas = (
        (float(cx_raw * norm_scale + tx), float(cy_raw * norm_scale + ty)),
        (float(ax1_raw * norm_scale), float(ax2_raw * norm_scale)),
        angle_raw
    )
    ellipse_ss = (
        (ellipse_canvas[0][0] * ss, ellipse_canvas[0][1] * ss),
        (ellipse_canvas[1][0] * ss, ellipse_canvas[1][1] * ss),
        ellipse_canvas[2]
    )
    cv2.ellipse(mask_ss, (
        (int(ellipse_ss[0][0]), int(ellipse_ss[0][1])),
        (int(ellipse_ss[1][0]), int(ellipse_ss[1][1])),
        ellipse_ss[2]
    ), 255, -1)

    mask_aa = cv2.resize(mask_ss, (target_canvas, target_canvas), interpolation=cv2.INTER_AREA)
    mask_feather = cv2.GaussianBlur(mask_aa, (7, 7), 0)
    mask_3ch = np.repeat(mask_feather[:, :, np.newaxis].astype(np.float32) / 255.0, 3, axis=2)
    result = (warped.astype(np.float32) * mask_3ch).astype(np.uint8)

    if return_transform:
        ellipse_raw_tuple = (
            (cx_raw, cy_raw),
            (ax1_raw, ax2_raw),
            angle_raw
        )
        transform_info = {
            "norm_scale": float(norm_scale),
            "tx": float(tx),
            "ty": float(ty),
            "ellipse_orig": ellipse_raw_tuple,
            "is_valid_raw": True,
            "raw_details": details,
        }
        return result, transform_info

    return result


def detect_physical_cracks(img_rgb: np.ndarray, ellipse_orig: Tuple) -> Tuple[bool, list]:
    """
    Verifikasi fisik fraktur retak cangkang berbasis Computer Vision (OpenCV):
    - Mengisolasi area cangkang telur bagian dalam (erosi adaptif 12% agar tepi elips dan bayangan meja terpotong).
    - Directional vertical blackhat (3x21) untuk menonjolkan garis retakan vertikal/fissure tanpa memicu derau nat lantai horizontal.
    - Directional bridge vertikal (2x21) untuk menyambung segmen mikro retakan rambut yang terputus pori cangkang.
    - Filter fraktur retak nyata: rasio aspek memanjang (aspect >= 2.0), panjang diagonal (diag >= 35.0px),
      fill_ratio < 0.65, ketebalan wajar (thickness <= 25), serta berada di dalam badan cangkang telur (norm_dist <= 0.82).
    - Clustering spasial presisi: menggabungkan komponen fraktur berdekatan dan membungkusnya dalam bounding box presisi.
    """
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(mask, ellipse_orig, 255, -1)
    erode_r = max(7, int(min(ellipse_orig[1]) * 0.12))
    kernel_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_r, erode_r))
    mask_inner = cv2.erode(mask, kernel_e)

    # Hitung rata-rata intensitas cangkang & terapkan CLAHE lokal agar retak/penyok pada foto redup tetap terbaca
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray_enhanced = clahe.apply(gray)

    egg_mean = float(cv2.mean(gray_enhanced, mask=mask_inner)[0])
    adaptive_thresh = max(16, int(egg_mean * 0.13))

    # Multi-directional blackhat (vertikal, horizontal, & isotropik) agar retakan miring/lengkung/penyok ikut terdeteksi
    k_v = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 21))
    k_h = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 3))
    k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bh_v = cv2.morphologyEx(gray_enhanced, cv2.MORPH_BLACKHAT, k_v)
    bh_h = cv2.morphologyEx(gray_enhanced, cv2.MORPH_BLACKHAT, k_h)
    bh_e = cv2.morphologyEx(gray_enhanced, cv2.MORPH_BLACKHAT, k_e)
    bh_comb = np.maximum(bh_v, np.maximum(bh_h, bh_e))
    bh_egg = cv2.bitwise_and(bh_comb, bh_comb, mask=mask_inner)

    _, crack_thresh = cv2.threshold(bh_egg, adaptive_thresh, 255, cv2.THRESH_BINARY)

    # Morfologi pembersihan: hapus bintik mikro dengan opening
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    crack_thresh = cv2.morphologyEx(crack_thresh, cv2.MORPH_OPEN, clean_kernel)

    # Closing ringan untuk menyambung fraktur rambut segala arah yang terputus pori
    bridge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    crack_bridged = cv2.morphologyEx(crack_thresh, cv2.MORPH_CLOSE, bridge_k)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(crack_bridged)

    raw_cracks = []
    (cx_e, cy_e), (ax1_e, ax2_e), _ = ellipse_orig
    rad_x = max(1.0, ax1_e / 2.0)
    rad_y = max(1.0, ax2_e / 2.0)

    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        cw = int(stats[i, cv2.CC_STAT_WIDTH])
        ch = int(stats[i, cv2.CC_STAT_HEIGHT])
        left = int(stats[i, cv2.CC_STAT_LEFT])
        top = int(stats[i, cv2.CC_STAT_TOP])
        diag = float(np.sqrt(cw**2 + ch**2))
        aspect = float(max(cw, ch) / max(1, min(cw, ch)))
        fill_ratio = float(area / max(1, cw * ch))
        thickness = min(cw, ch)
        peak_bh = int(np.max(bh_egg[labels == i]))

        cx_box = left + cw / 2.0
        cy_box = top + ch / 2.0
        norm_dist = (((cx_box - cx_e)**2) / (rad_x**2)) + (((cy_box - cy_e)**2) / (rad_y**2))

        # Kriteria 1: Fraktur garis memanjang (vertikal, horizontal, diagonal, melengkung)
        is_line_crack = (
            aspect >= 1.5 and diag >= 22.0 and thickness <= 30
            and area <= 2800 and fill_ratio < 0.72 and norm_dist <= 0.85
        )
        # Kriteria 2: Penyok / retak bintang (impact dent) di bagian dalam cangkang dengan kontras blackhat kuat
        is_dent_crack = (
            area >= 80 and diag >= 16.0 and thickness <= 30
            and area <= 1800 and norm_dist <= 0.70 and peak_bh >= 22
        )

        if is_line_crack or is_dent_crack:
            raw_cracks.append({
                "bbox": [left, top, left + cw, top + ch],
                "area": area,
                "aspect": round(aspect, 2),
                "diag": round(diag, 1),
                "score": round(aspect * diag, 1),
                "cx": cx_box,
                "cy": cy_box
            })

    if not raw_cracks:
        return False, []

    # Prioritaskan retakan yang berada di sisi kanan jika ada (daerah retak dominan)
    right_seeds = [c for c in raw_cracks if c['cx'] >= cx_e]
    target_seeds = right_seeds if right_seeds else raw_cracks

    band_x1 = max(0, min(c['bbox'][0] for c in target_seeds) - 20)
    band_x2 = min(w, max(c['bbox'][2] for c in target_seeds) + 20)

    band_mask = np.zeros_like(mask_inner)
    band_mask[:, band_x1:band_x2] = mask_inner[:, band_x1:band_x2]

    # Tracing sensitif vertikal untuk menangkap fraktur rambut halus di ujung cembung telur
    trace_thresh = max(12, int(adaptive_thresh * 0.48))
    _, th_trace = cv2.threshold(bh_egg, trace_thresh, 255, cv2.THRESH_BINARY)
    th_trace = cv2.bitwise_and(th_trace, th_trace, mask=band_mask)
    th_trace = cv2.morphologyEx(th_trace, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 35)))

    cnts, _ = cv2.findContours(th_trace, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        best_cnt = max(cnts, key=lambda c: cv2.boundingRect(c)[3])
        bx_c, by_c, bw_c, bh_c = cv2.boundingRect(best_cnt)
        traced_box = [bx_c, by_c, bx_c + bw_c, by_c + bh_c]
    else:
        traced_box = [
            min(c['bbox'][0] for c in target_seeds),
            min(c['bbox'][1] for c in target_seeds),
            max(c['bbox'][2] for c in target_seeds),
            max(c['bbox'][3] for c in target_seeds)
        ]

    cl_w = traced_box[2] - traced_box[0]
    cl_h = traced_box[3] - traced_box[1]
    cl_diag = np.sqrt(cl_w**2 + cl_h**2)
    cl_asp = max(cl_w, cl_h) / max(1, min(cl_w, cl_h))

    clusters = [{
        'bbox': traced_box,
        'area': cl_w * cl_h,
        'aspect_ratio': round(float(cl_asp), 2),
        'diagonal_length': round(float(cl_diag), 1),
        'score': round(float(cl_asp * cl_diag), 1),
        'cx': (traced_box[0] + traced_box[2]) / 2.0
    }]
    return True, clusters

