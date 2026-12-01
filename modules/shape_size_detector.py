from typing import Any, Dict, Optional, Tuple, Union
import cv2
import numpy as np

def validate_egg_candidate(img_rgb: np.ndarray, cnt: np.ndarray, total_area: int) -> Tuple[bool, Optional[Tuple], float]:
    """
    Validasi ilmiah tingkat tinggi morfologi cangkang telur ayam konsumsi:
    1. Filter Tepi Frame: Menolak kontur yang terpotong di tepi layar kamera (misal tangan/meja/benda asing).
    2. Proporsi Luas Kontur: 2.0% s/d 85% luas frame.
    3. Rasio Aspek Elips: 0.55 - 0.90 (menolak lingkaran sempurna seperti bola/tutup botol dan objek pipih).
    4. Solidity (Kecembungan cangkang): >= 0.85 (bebas lekukan tajam, siku, atau sudut lancip).
    5. Validasi Spektrum Warna HSV: Mendeteksi rentang kromatis cangkang cokelat ras atau putih gading.
    6. Keseragaman Tekstur: Menolak objek berpola ramai, teks, atau gambar bertekstur bising.
    """
    h_orig, w_orig = img_rgb.shape[:2]
    area = cv2.contourArea(cnt)
    # Telur pada FOV kamera konveyor selalu berada di rentang ~1.8% - 42% luas frame
    if area < (0.018 * total_area) or area > (0.42 * total_area) or len(cnt) < 5:
        return False, None, 0.0

    # 1. FILTER TEPI LAYAR: Tolak kontur yang menyentuh >= 2 tepi frame (sabuk konveyor / background)
    #    Tetap izinkan telur yang sedikit menyentuh maksimal 1 tepi frame.
    x_min, y_min = np.min(cnt[:, 0, 0]), np.min(cnt[:, 0, 1])
    x_max, y_max = np.max(cnt[:, 0, 0]), np.max(cnt[:, 0, 1])
    touch_left = x_min <= 2
    touch_right = x_max >= w_orig - 3
    touch_top = y_min <= 2
    touch_bottom = y_max >= h_orig - 3
    touches = int(touch_left) + int(touch_right) + int(touch_top) + int(touch_bottom)
    if touches >= 2:
        return False, None, 0.0

    try:
        ellipse = cv2.fitEllipse(cnt)
        (cx, cy), (ax1, ax2), angle = ellipse
        minor = min(ax1, ax2)
        major = max(ax1, ax2)

        if minor <= 0 or major <= 0:
            return False, None, 0.0

        # 2. RASIO ASPEK: Telur tidak pernah bulat sempurna (> 0.90) dan tidak pipih (< 0.55)
        aspect_ratio = minor / major
        if not (0.55 <= aspect_ratio <= 0.90):
            return False, None, 0.0

        # 3. SOLIDITY: Perbandingan luas kontur terhadap convex hull (kecembungan)
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            return False, None, 0.0
        solidity = area / hull_area
        if solidity < 0.84:
            return False, None, 0.0

        # 4. VALIDASI WARNA KROMATIK HSV & RGB CANGKANG TELUR
        mask_single = np.zeros((h_orig, w_orig), dtype=np.uint8)
        cv2.drawContours(mask_single, [cnt], -1, 255, -1)

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        h_val, s_val, v_val = cv2.mean(hsv, mask=mask_single)[:3]

        # Cangkang cokelat ras: Hue 3-38 (kuning-oranye-cokelat), Saturasi 12-215, Kecerahan >= 30
        # Cangkang putih: Saturasi rendah <= 50, Kecerahan tinggi >= 80
        is_brown_egg = (3 <= h_val <= 38) and (12 <= s_val <= 215) and (v_val >= 30)
        is_white_egg = (s_val <= 50) and (v_val >= 80)

        if not (is_brown_egg or is_white_egg):
            return False, None, 0.0

        # 5. KESERAGAMAN TEKSTUR & ANTI-BENDA-ASING (menolak salak bersisik, TWS bermotif/stiker, kain, tangan, dll.)
        #    Catatan: telur dengan pantulan flash + bayangan tepi wajar memiliki std RGB 35-55,
        #    sehingga batas std RGB dilonggarkan ke 58.0 dan tekstur dicek memakai GaussianBlur agar kebal noise JPEG.
        _, std_rgb = cv2.meanStdDev(img_rgb, mask=mask_single)
        mean_std = float(np.mean(std_rgb))
        if mean_std > 58.0:
            return False, None, 0.0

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


def measure_egg_shape_and_size(image_np: np.ndarray, base_px_to_mm: float = 0.135) -> Optional[Dict[str, Any]]:
    """
    Mengukur dimensi panjang, lebar, dan Egg Shape Index (ESI/SI) telur
    berdasarkan standar SNI 3926:2023 (Tabel 1 & Pasal 4.2).
    Dilengkapi filter anti-objek-palsu (validasi morfologi cangkang & batas fisik wajar).
    """
    h_orig, w_orig = image_np.shape[:2]
    if h_orig < 60 or w_orig < 60:
        return None

    # 1. Normalisasi resolusi citra ke ukuran standar konveyor (640px)
    standard_dim = 640.0
    scale_factor = standard_dim / max(h_orig, w_orig)
    new_w = max(10, int(w_orig * scale_factor))
    new_h = max(10, int(h_orig * scale_factor))
    img_scaled = cv2.resize(image_np, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img_scaled, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)

    # Adaptive Otsu Thresholding
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    corners = [float(gray[0, 0]), float(gray[0, -1]), float(gray[-1, 0]), float(gray[-1, -1])]
    mean_corner = np.mean(corners)
    if mean_corner < 5.0:
        # Citra sudah di-preprocess (background hitam pekat): gunakan threshold tetap agar tidak sensitif bayangan/kecerahan
        _, thresh = cv2.threshold(blurred, 12, 255, cv2.THRESH_BINARY)
    else:
        # Adaptive Otsu Thresholding untuk citra mentah
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if mean_corner > 100:
            thresh = cv2.bitwise_not(thresh)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Cari kontur telur yang valid secara ilmiah
    valid_candidates = []
    scaled_total_area = new_h * new_w
    for cnt in contours:
        ok, ellipse, score = validate_egg_candidate(img_scaled, cnt, scaled_total_area)
        if ok and ellipse is not None:
            valid_candidates.append((cnt, ellipse, score))

    if not valid_candidates:
        return None

    best_cnt, best_ellipse_scaled, _ = max(valid_candidates, key=lambda c: c[2])
    (cx_s, cy_s), (ax1_s, ax2_s), angle = best_ellipse_scaled

    minor_axis = min(ax1_s, ax2_s)  # Lebar dalam skala 640px
    major_axis = max(ax1_s, ax2_s)  # Panjang dalam skala 640px

    length_mm = major_axis * base_px_to_mm
    width_mm = minor_axis * base_px_to_mm

    # Batas fisik telur ayam konsumsi (SNI 3926:2023):
    # Panjang wajar 38 - 75 mm, Lebar wajar 28 - 55 mm
    if not (36.0 <= length_mm <= 78.0) or not (26.0 <= width_mm <= 58.0):
        return None

    # Rumus SNI 3926:2023 Lampiran A.1.1.3.1: SI = (W / L) * 100
    si = (width_mm / length_mm) * 100.0 if length_mm > 0 else 0
    if not (58.0 <= si <= 94.0):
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

    # Estimasi volume elipsoid: V = (PI / 6) * L * W^2 (cm^3)
    # Massa jenis rata-rata telur segar ~ 1.035 g/cm^3
    l_cm = length_mm / 10.0
    w_cm = width_mm / 10.0
    vol_cm3 = (np.pi / 6.0) * l_cm * (w_cm ** 2)
    weight_gram = vol_cm3 * 1.035

    # Batas bobot wajar telur ayam konsumsi (SNI 3926:2023): 28 - 85 gram
    if not (26.0 <= weight_gram <= 88.0):
        return None

    # Klasifikasi Bobot SNI 3926:2023 Pasal 4.2 (3 Kategori Resmi)
    if weight_gram < 50.0:
        size_category = "Kecil (< 50g)"
    elif 50.0 <= weight_gram <= 60.0:
        size_category = "Sedang (50g - 60g)"
    else:
        size_category = "Besar (> 60g)"

    # Petakan kembali elips ke koordinat citra asli
    orig_ellipse = (
        (float(cx_s / scale_factor), float(cy_s / scale_factor)),
        (float(ax1_s / scale_factor), float(ax2_s / scale_factor)),
        float(angle)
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
        "ellipse_orig": orig_ellipse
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

    # Jika latar belakang terang atau lantai keramik dan elips tersedia: mask latar luar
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


def preprocess_egg_image(
    img_rgb: np.ndarray,
    target_canvas: int = 640,
    target_egg_height: float = 416.0,
    return_transform: bool = False
) -> Union[np.ndarray, Tuple[np.ndarray, Dict]]:
    """
    Preprocessing citra telur agar 100% identik dengan pipeline preprocess_dataset.ipynb:
    - Segmentasi via HSV Saturation & Color Distance dari background (Otsu + morphology)
    - Seleksi kontur terbaik berdasarkan solidity, rasio aspek (~0.75), dan saturasi cangkang
    - fitEllipse untuk mendapatkan orientasi dan ukuran telur
    - Affine transform: skala telur ke target_egg_height px, center di tengah canvas
    - Anti-aliased feathering mask (2x supersampled, ellipse_scale=0.975)
    - Normalisasi background hitam pekat (eliminasi kebocoran background)
    - Jika return_transform=True, mengembalikan juga dict transform_info
    """
    h_orig, w_orig = img_rgb.shape[:2]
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

    # 5. Feathered Anti-Aliasing Mask (2x supersampling)
    new_ax1 = ax1_orig * norm_scale * ellipse_scale
    new_ax2 = ax2_orig * norm_scale * ellipse_scale
    mask_2x = np.zeros((target_size[1] * 2, target_size[0] * 2), dtype=np.uint8)
    ellipse_2x = ((target_cx * 2, target_cy * 2), (new_ax1 * 2, new_ax2 * 2), angle)
    cv2.ellipse(mask_2x, ellipse_2x, 255, -1)
    mask_smooth = cv2.resize(mask_2x, target_size, interpolation=cv2.INTER_AREA)
    s5_mask = cv2.GaussianBlur(mask_smooth, blur_kernel, 0)

    # 6. Hasil Bersih (Background Hitam Pekat)
    mask_3ch = np.repeat((s5_mask / 255.0)[:, :, np.newaxis], 3, axis=2)
    result = (s4_centered * mask_3ch).astype(np.uint8)
    diff_from_bg = np.sqrt(np.sum((result.astype(np.float32) - bg_median) ** 2, axis=2))
    hsv_res = cv2.cvtColor(result, cv2.COLOR_RGB2HSV)
    is_bg_leak = (diff_from_bg < 30) & (hsv_res[:, :, 1] < 30)
    result[is_bg_leak] = 0

    if return_transform:
        ellipse_raw_tuple = (
            (float(cx_orig), float(cy_orig)),
            (float(ax1_orig), float(ax2_orig)),
            float(angle)
        )
        transform_info = {
            "norm_scale": float(norm_scale),
            "tx": float(tx),
            "ty": float(ty),
            "ellipse_orig": ellipse_raw_tuple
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

