import os
import sys
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

OUT_DIR = r"d:\github_rama\Egg-SortingSystem\diagram_arsitektur"
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# HELPER: Draw rounded rectangle card with text (Clean, Concise, Pure White)
# -----------------------------------------------------------------------------
def draw_card(ax, x, y, w, h, title, subtitle, bullets, bg_color="#FFFFFF", border_color="#1E293B", title_color="#0F172A", text_color="#1E293B", title_size=11, sub_size=9, bullet_size=8.5, lw=1.8):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.2,rounding_size=1.0",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=lw,
        zorder=2
    )
    ax.add_patch(box)
    
    # Title
    curr_y = y + h - 1.4
    ax.text(x + w / 2.0, curr_y, title, ha='center', va='top', fontsize=title_size, fontweight='bold', color=title_color, zorder=3)
    curr_y -= 1.6
    
    # Subtitle
    if subtitle:
        ax.text(x + w / 2.0, curr_y, subtitle, ha='center', va='top', fontsize=sub_size, fontstyle='italic', fontweight='bold', color=border_color, zorder=3)
        curr_y -= 1.8
        
    # Divider line
    if bullets:
        ax.plot([x + 1.2, x + w - 1.2], [curr_y + 0.3, curr_y + 0.3], color=border_color, lw=0.9, alpha=0.35, zorder=3)
        curr_y -= 1.0
        
        for b in bullets:
            ax.text(x + 1.5, curr_y, f"• {b}", ha='left', va='top', fontsize=bullet_size, fontweight='medium', color=text_color, zorder=3)
            curr_y -= 1.65

def draw_arrow(ax, x1, y1, x2, y2, label="", color="#334155", lw=2, label_pos="center", label_offset=(0, 0), dashed=False):
    linestyle = '--' if dashed else '-'
    ax.annotate(
        "",
        xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="->",
            color=color,
            lw=lw,
            linestyle=linestyle,
            shrinkA=4, shrinkB=4,
            mutation_scale=14
        ),
        zorder=4
    )
    if label:
        if label_pos == "center":
            lx, ly = (x1 + x2) / 2.0 + label_offset[0], (y1 + y2) / 2.0 + label_offset[1]
        elif label_pos == "start":
            lx, ly = x1 + label_offset[0], y1 + label_offset[1]
        else:
            lx, ly = x2 + label_offset[0], y2 + label_offset[1]
        ax.text(lx, ly, label, ha='center', va='center', fontsize=8, fontweight='bold', color=color,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=color, alpha=0.95, lw=0.8), zorder=5)

# =============================================================================
# 1. DIAGRAM 1: ENTIRE SYSTEM ARCHITECTURE (PORTRAIT - WORD DOC A4)
# =============================================================================
def generate_diagram1_portrait():
    fig, ax = plt.subplots(figsize=(10, 14.14), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 140)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    # Main Header
    ax.text(50, 137, "ARSITEKTUR SISTEM PEMILAH TELUR SNI 3926:2023", ha='center', va='top', fontsize=15, fontweight='bold', color='#0F172A')
    ax.text(50, 134.5, "Entire System Architecture: Kamera, OpenCV, YOLOv8-seg, SNI, Gemini LLM & IoT ESP32", ha='center', va='top', fontsize=9, color='#475569')

    # Layer 1: Input Sensor
    draw_card(ax, 15, 122, 70, 9.5,
              "1. INPUT CITRA",
              "Kamera Inspeksi & Unggahan",
              ["Akuisisi citra permukaan cangkang telur",
               "Format citra RGB standar (JPEG / PNG)"],
              "#FFFFFF", "#16A34A", title_color="#14532D", text_color="#1F2937", title_size=10.5, sub_size=8.5, bullet_size=8)

    # Layer 2: Frontend Vue.js
    draw_card(ax, 15, 106, 70, 12,
              "2. USER INTERFACE (FRONTEND)",
              "Dashboard Web Vue.js",
              ["Kontrol kamera & upload citra telur",
               "Visualisasi bounding box cacat YOLOv8",
               "Tampilan nilai ESI, bobot fisik & grade SNI",
               "Chatbot interaktif asisten auditor mutu"],
              "#FFFFFF", "#2563EB", title_color="#1E3A8A", text_color="#1F2937", title_size=10.5, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 50, 122, 50, 118, label="Citra RGB", color="#16A34A", lw=2)

    # Layer 3: Backend Flask API Container
    big_box = patches.FancyBboxPatch((8, 43), 84, 57.5, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor="#FFFFFF", edgecolor="#9333EA", linewidth=2.0, zorder=1)
    ax.add_patch(big_box)
    ax.text(50, 98.2, "3. BACKEND FLASK REST API (app_flask.py)", ha='center', va='top', fontsize=11.5, fontweight='bold', color='#581C87')
    ax.text(50, 95.8, "Pengendali Komputasi AI, Visi Komputer, dan Logika Standar SNI", ha='center', va='top', fontsize=8.5, fontstyle='italic', color='#7E22CE')

    # Sub-box 3A: OpenCV
    draw_card(ax, 11, 74, 37, 19.5,
              "3A. OpenCV Vision",
              "Geometri, ESI & Bobot",
              ["Normalisasi canvas 640x640 & centering",
               "Fitting elips sumbu mayor (L) & minor (W)",
               "Indeks bentuk: ESI = (W/L) x 100%",
               "Estimasi volume & bobot fisik (gram)",
               "Kategori ukuran: Kecil, Sedang, Besar"],
              "#FFFFFF", "#D97706", title_color="#78350F", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    # Sub-box 3B: YOLOv8-seg
    draw_card(ax, 52, 74, 37, 19.5,
              "3B. YOLOv8-seg",
              "Deteksi Cacat Kerabang",
              ["Segmentasi cacat retak (cracked)",
               "Segmentasi cacat kotoran (dirt)",
               "Filter spasial kontur cangkang",
               "Verifikasi fraktur fisik nyata (OpenCV)",
               "Penyelarasan koordinat ke citra asli"],
              "#FFFFFF", "#E11D48", title_color="#881337", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    # Sub-box 3C: Decision Engine SNI
    draw_card(ax, 15, 45, 70, 17,
              "3C. Decision Engine SNI 3926:2023 (modules/grading_logic.py)",
              "Hierarki Aturan Keputusan Standar Mutu Telur (3 Jalur)",
              ["Utuh, bersih, SI Normal 72-76% -> Grade A / Mutu I (Gate 1)",
               "Utuh, noda <= 1/32, SI Normal 72-76% -> Grade B / Mutu II (Gate 2)",
               "Retak, noda > 1/32, atau SI Abnormal (Mutu III SNI) -> Grade C / Reject (Gate 3)",
               "Indeks Bentuk SNI: Normal (72-76%), Abnormal (<72% / >76%)",
               "Bobot Pasal 4.2: Kecil (<50g), Sedang (50-60g), Besar (>60g)"],
              "#FFFFFF", "#059669", title_color="#064E3B", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    # Arrows between Vue and Flask
    draw_arrow(ax, 43, 106, 43, 100.5, label="POST /predict", color="#2563EB", lw=2, label_offset=(-4, 0))
    draw_arrow(ax, 57, 100.5, 57, 106, label="Response JSON", color="#9333EA", lw=2, label_offset=(4, 0), dashed=True)

    draw_arrow(ax, 29.5, 74, 35, 62, color="#D97706", lw=1.8)
    draw_arrow(ax, 70.5, 74, 65, 62, color="#E11D48", lw=1.8)

    # Layer 4: Gemini LLM
    draw_card(ax, 8, 16, 40, 21,
              "4. CLOUD LLM AUDITOR",
              "Google Gemini (gemini-3.5-flash)",
              ["Auditor mutu resmi SNI 3926:2023",
               "Menerima vektor data hasil grading",
               "Pembangkitan narasi laporan audit:",
               " • Analisis kondisi fisik kerabang",
               " • Justifikasi mutu berdasar pasal SNI",
               " • Saran penanganan komersial",
               "Layanan chatbot interaktif real-time"],
              "#FFFFFF", "#CA8A04", title_color="#713F12", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    # Layer 5: IoT & Hardware Actuator
    draw_card(ax, 52, 16, 40, 21,
              "5. IOT & MEKANIKAL KONVEYOR",
              "Firebase Realtime DB & ESP32",
              ["Sync real-time: /current_sorting",
               "Riwayat sortir: /sorting_history",
               "ESP32 membaca perintah via WiFi",
               "Aktuator Servo Gate Pemilah Fisik:",
               " • Gate 1 -> Jalur Grade A (Mutu I)",
               " • Gate 2 -> Jalur Grade B (Mutu II)",
               " • Gate 3 -> Jalur Grade C (Reject)"],
              "#FFFFFF", "#4F46E5", title_color="#312E81", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    # Arrows from Decision Engine to Gemini and Firebase
    draw_arrow(ax, 24, 45, 21, 37, label="Vektor Grading", color="#059669", lw=1.8, label_offset=(-2.5, 0))
    draw_arrow(ax, 68, 45, 72, 37, label="Payload Sortir (Gate 1/2/3)", color="#059669", lw=1.8, label_offset=(4, 0))
    draw_arrow(ax, 36, 37, 39, 45, label="Narasi Audit", color="#CA8A04", lw=1.8, dashed=True, label_offset=(2.5, 0))

    out_file = os.path.join(OUT_DIR, "diagram_entire_system_portrait_word.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, facecolor='#FFFFFF', edgecolor='none', bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {out_file}")

# =============================================================================
# 2. DIAGRAM 1: ENTIRE SYSTEM ARCHITECTURE (LANDSCAPE - PPT 16:9)
# =============================================================================
def generate_diagram1_landscape():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    # Header
    ax.text(80, 88, "ARSITEKTUR SISTEM PEMILAH & PENILAI MUTU TELUR (ENTIRE SYSTEM)", ha='center', va='top', fontsize=15, fontweight='bold', color='#0F172A')
    ax.text(80, 85.5, "Integrasi Kamera, OpenCV Vision, YOLOv8-seg, Decision Engine SNI, Gemini LLM & IoT ESP32", ha='center', va='top', fontsize=9.5, color='#475569')

    # Col 1: Input & Frontend UI (x=4 to 34)
    draw_card(ax, 4, 52, 30, 27,
              "1. INPUT CITRA",
              "Kamera Industri Konveyor",
              ["Akuisisi citra cangkang telur",
               "Format citra RGB (JPEG / PNG)",
               "Resolusi tinggi tanpa kompresi rusak",
               "Dukungan file upload & live camera"],
              "#FFFFFF", "#16A34A", title_color="#14532D", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    draw_card(ax, 4, 6, 30, 39,
              "2. FRONTEND UI",
              "Dashboard Web Vue.js",
              ["Kontrol kamera & upload citra",
               "Live monitoring status konveyor",
               "Visualisasi bounding box cacat",
               "Display metrik ESI & bobot fisik",
               "Penetapan Grade A / B / C (Reject)",
               "Tampilan teks narasi audit Gemini",
               "Chatbot interaktif asisten SNI"],
              "#FFFFFF", "#2563EB", title_color="#1E3A8A", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    draw_arrow(ax, 19, 52, 19, 45, label="Citra RGB", color="#16A34A", lw=2)

    # Col 2: Core Backend Flask API (Container x=38 to 110)
    big_box = patches.FancyBboxPatch((38, 6), 72, 73, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor="#FFFFFF", edgecolor="#9333EA", linewidth=2.0, zorder=1)
    ax.add_patch(big_box)
    ax.text(74, 77.5, "3. COMPUTING & DECISION LAYER (FLASK REST API)", ha='center', va='top', fontsize=12, fontweight='bold', color='#581C87')

    # Sub-box 3A: OpenCV
    draw_card(ax, 40, 42, 32, 30,
              "3A. OpenCV Vision",
              "Geometri, ESI & Bobot",
              ["Canvas gelap 640x640 & centering",
               "Fitting elips sumbu mayor & minor",
               "Indeks bentuk: ESI = (W/L) x 100%",
               "Estimasi volume: V = (π/6)·L·W²",
               "Estimasi bobot: m = V x 1.035 g",
               "Klasifikasi ukuran: Kecil, Sedang, Besar"],
              "#FFFFFF", "#D97706", title_color="#78350F", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.5)

    # Sub-box 3B: YOLOv8-seg
    draw_card(ax, 76, 42, 32, 30,
              "3B. YOLOv8-seg",
              "Deteksi Cacat Kerabang",
              ["Segmentasi retak kerabang (cracked)",
               "Segmentasi noda kotoran (dirt)",
               "Filter spasial batas cangkang",
               "NMS pembersihan box bertumpuk",
               "Verifikasi fraktur fisik (OpenCV)",
               "Mapping koordinat ke citra asli"],
              "#FFFFFF", "#E11D48", title_color="#881337", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.5)

    # Sub-box 3C: Decision Engine SNI
    draw_card(ax, 40, 9, 68, 28,
              "3C. Decision Engine Mutu SNI 3926:2023 (modules/grading_logic.py)",
              "Hierarki Aturan Keputusan Standar Mutu Telur (3 Jalur)",
              ["Utuh, bersih, SI Normal 72-76% -> Grade A / Mutu I (Gate 1)",
               "Utuh, noda <= 1/32, SI Normal 72-76% -> Grade B / Mutu II (Gate 2)",
               "Retak, noda > 1/32, atau SI Abnormal (Mutu III SNI) -> Grade C / Reject",
               "Bentuk SNI: Normal (72-76%) | Abnormal (<72% / >76%)",
               "Bobot Pasal 4.2: Kecil (<50g), Sedang (50-60g), Besar (>60g)"],
              "#FFFFFF", "#059669", title_color="#064E3B", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.5)

    # Arrows between Vue and Flask
    draw_arrow(ax, 34, 30, 38, 30, label="POST /predict", color="#2563EB", lw=2, label_offset=(0, 2))
    draw_arrow(ax, 38, 20, 34, 20, label="Response JSON", color="#9333EA", lw=2, dashed=True, label_offset=(0, -2))

    draw_arrow(ax, 56, 42, 60, 37, color="#D97706", lw=1.8)
    draw_arrow(ax, 92, 42, 88, 37, color="#E11D48", lw=1.8)

    # Col 3: Cloud Gemini LLM (x=114 to 156, top)
    draw_card(ax, 114, 46, 42, 33,
              "4. CLOUD LLM AUDITOR",
              "Google Gemini (gemini-3.5-flash)",
              ["Peran: Auditor Mutu & Ahli SNI 3926:2023",
               "Menerima vektor data grading JSON",
               "Pembangkitan narasi audit formal:",
               " • Analisis cacat & geometri telur",
               " • Justifikasi vonis berdasar SNI",
               " • Rekomendasi penanganan telur",
               "Layanan chatbot interaktif real-time"],
              "#FFFFFF", "#CA8A04", title_color="#713F12", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    # Col 4: IoT & Servo Gate (x=114 to 156, bottom)
    draw_card(ax, 114, 6, 42, 36,
              "5. IOT & MEKANIKAL KONVEYOR",
              "Firebase Realtime DB & ESP32",
              ["Sync real-time: /current_sorting",
               "Riwayat sortir: /sorting_history",
               "ESP32 membaca perintah via WiFi",
               "Aktuator Servo Gate Pemilah Konveyor:",
               " • Gate 1 -> Jalur Grade A (Mutu I)",
               " • Gate 2 -> Jalur Grade B (Mutu II)",
               " • Gate 3 -> Jalur Grade C (Reject)"],
              "#FFFFFF", "#4F46E5", title_color="#312E81", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    draw_arrow(ax, 108, 28, 114, 55, label="Vektor Grading", color="#059669", lw=1.8, label_offset=(0, 2))
    draw_arrow(ax, 114, 50, 108, 24, label="Teks Narasi", color="#CA8A04", lw=1.8, dashed=True, label_offset=(0, -2))
    draw_arrow(ax, 108, 18, 114, 18, label="Payload Sortir (Gate 1/2/3)", color="#4F46E5", lw=1.8, label_offset=(0, 2))

    out_file = os.path.join(OUT_DIR, "diagram_entire_system_landscape_ppt.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, facecolor='#FFFFFF', edgecolor='none', bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {out_file}")

# =============================================================================
# 3. DIAGRAM 2: END-TO-END PIPELINE & DATAFLOW (PORTRAIT - WORD DOC A4)
# =============================================================================
def generate_diagram2_portrait():
    fig, ax = plt.subplots(figsize=(10, 14.14), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 140)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    ax.text(50, 137, "PIPELINE END-TO-END PROSES INSPEKSI TELUR", ha='center', va='top', fontsize=14, fontweight='bold', color='#0F172A')
    ax.text(50, 134.5, "Urutan Aliran Data & Tahap Pemrosesan dari Citra Masukan hingga Sortir Fisik SNI", ha='center', va='top', fontsize=9, color='#475569')

    # Step 1
    draw_card(ax, 15, 122, 70, 9.5,
              "TAHAP 1: AKUISISI CITRA",
              "Kamera Konveyor & Dashboard Vue.js",
              ["Kamera menangkap frame citra telur",
               "Dashboard mengirim citra via POST /api/v1/predict"],
              "#FFFFFF", "#16A34A", title_color="#14532D", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 50, 122, 50, 117.5, color="#16A34A", lw=2)

    # Step 2
    draw_card(ax, 15, 106, 70, 11.5,
              "TAHAP 2: VALIDASI & NORMALISASI CITRA",
              "Modul OpenCV Preprocessing",
              ["Validasi morfologi cangkang telur (tolak benda asing)",
               "Isolasi pigmen cangkang dengan HSV Saturation",
               "Centering telur ke (320, 320) & zoom kanvas gelap 640x640"],
              "#FFFFFF", "#0284C7", title_color="#0C4A6E", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 50, 106, 50, 101, color="#0284C7", lw=2)

    # Step 3
    draw_card(ax, 10, 80, 38, 20,
              "TAHAP 3A: GEOMETRI & BOBOT",
              "OpenCV Morphology & Geometry",
              ["Fitting elips kontur cangkang",
               "Sumbu mayor (L) & minor (W) mm",
               "Indeks bentuk: ESI = (W/L) x 100%",
               "Estimasi volume: V = (π/6)·L·W²",
               "Estimasi bobot: m = V x 1.035 g",
               "Kategori bobot: Kecil, Sedang, Besar"],
              "#FFFFFF", "#D97706", title_color="#78350F", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    draw_card(ax, 52, 80, 38, 20,
              "TAHAP 3B: DETEKSI CACAT AI",
              "YOLOv8-seg + OpenCV Consensus",
              ["Segmentasi retak kerabang (cracked)",
               "Segmentasi noda kotoran (dirt)",
               "Filter spasial batas cangkang",
               "NMS pembersihan box bertumpuk",
               "Verifikasi fraktur fisik nyata OpenCV",
               "Mapping koordinat ke citra asli"],
              "#FFFFFF", "#E11D48", title_color="#881337", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    draw_arrow(ax, 40, 106, 29, 100, color="#D97706", lw=1.8)
    draw_arrow(ax, 60, 106, 71, 100, color="#E11D48", lw=1.8)

    # Step 4
    draw_card(ax, 15, 56, 70, 18,
              "TAHAP 4: DECISION ENGINE MUTU SNI 3926:2023",
              "Hierarki Aturan Evaluasi Mutu Otomatis (3 Jalur)",
              ["Utuh, Bersih, SI Normal -> GRADE A / MUTU I (Gate 1)",
               "Utuh, Noda <= 1/32, SI Normal -> GRADE B / MUTU II (Gate 2)",
               "Retak, Noda > 1/32, atau SI Abnormal (Mutu III SNI) -> GRADE C / REJECT",
               "Indeks Bentuk SNI: Normal (72-76%), Abnormal (<72% / >76%)",
               "Bobot Pasal 4.2: Kecil (<50g), Sedang (50-60g), Besar (>60g)"],
              "#FFFFFF", "#059669", title_color="#064E3B", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 29, 80, 40, 74, color="#D97706", lw=1.8)
    draw_arrow(ax, 71, 80, 60, 74, color="#E11D48", lw=1.8)

    # Step 5
    draw_card(ax, 10, 32, 38, 18,
              "TAHAP 5A: AUDIT GEMINI LLM",
              "Google Gemini (gemini-3.5-flash)",
              ["Pembangkitan narasi audit mutu formal",
               "Penjelasan justifikasi ilmiah hasil grading",
               "Rujukan pasal acuan SNI 3926:2023",
               "Layanan chatbot interaktif real-time"],
              "#FFFFFF", "#CA8A04", title_color="#713F12", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    draw_card(ax, 52, 32, 38, 18,
              "TAHAP 5B: SINKRONISASI IOT",
              "Firebase Realtime Database",
              ["Sync payload: /current_sorting",
               "Arsip log inspeksi: /sorting_history",
               "Transmisi nirkabel WiFi ke ESP32",
               "Memicu instruksi gerak aktuator"],
              "#FFFFFF", "#4F46E5", title_color="#312E81", text_color="#1F2937", title_size=9.5, sub_size=8, bullet_size=7.5)

    draw_arrow(ax, 35, 56, 29, 50, color="#CA8A04", lw=1.8)
    draw_arrow(ax, 65, 56, 71, 50, color="#4F46E5", lw=1.8)

    # Step 6
    draw_card(ax, 15, 10, 70, 16,
              "TAHAP 6: DUAL OUTPUT (DASHBOARD WEB & SORTIR FISIK)",
              "Eksekusi Simultan Layar & Perangkat Mekanikal",
              ["1. Display Web: Dashboard Vue.js menampilkan bounding box cacat,",
               "   tabel metrik 13 fitur SNI, dan narasi audit resmi Google Gemini.",
               "2. Sortir Fisik: Mikrokontroler ESP32 menggerakkan Servo Gate konveyor:",
               "   • Gate 1 -> Grade A | Gate 2 -> Grade B | Gate 3 -> Grade C (Reject)"],
              "#FFFFFF", "#475569", title_color="#0F172A", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=7.8)

    draw_arrow(ax, 29, 32, 38, 26, color="#CA8A04", lw=1.8)
    draw_arrow(ax, 71, 32, 62, 26, color="#4F46E5", lw=1.8)

    out_file = os.path.join(OUT_DIR, "diagram_pipeline_e2e_portrait_word.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, facecolor='#FFFFFF', edgecolor='none', bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {out_file}")

# =============================================================================
# 4. DIAGRAM 2: END-TO-END PIPELINE & DATAFLOW (LANDSCAPE - PPT 16:9)
# =============================================================================
def generate_diagram2_landscape():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    ax.set_xlim(0, 160)
    ax.set_ylim(0, 90)
    ax.axis('off')
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#FFFFFF')

    ax.text(80, 88, "PIPELINE END-TO-END ALUR DATA & PROSES INSPEKSI TELUR (SNI 3926:2023)", ha='center', va='top', fontsize=15, fontweight='bold', color='#0F172A')
    ax.text(80, 85.5, "Urutan Lengkap Pemrosesan: Input Citra, OpenCV Vision, YOLOv8-seg, Decision SNI, Gemini LLM & Sortir ESP32", ha='center', va='top', fontsize=9.5, color='#475569')

    # 4 Columns of Linear Flow
    # Col 1: Input & Preprocess (x=4 to 38)
    draw_card(ax, 4, 46, 34, 34,
              "TAHAP 1: INPUT CITRA",
              "Kamera & Dashboard Vue.js",
              ["Akuisisi citra cangkang telur",
               "Format citra RGB (JPEG/PNG)",
               "Dashboard mengemas payload",
               "Transmisi via REST API:",
               " • POST /api/v1/predict"],
              "#FFFFFF", "#16A34A", title_color="#14532D", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_card(ax, 4, 6, 34, 36,
              "TAHAP 2: PRA-PEMROSESAN",
              "OpenCV Preprocessing",
              ["Validasi bentuk cangkang telur",
               "Eliminasi objek non-telur / asing",
               "Isolasi pigmen cangkang (HSV)",
               "Hole-filling kilau pantulan lampu",
               "Auto-Centering ke titik (320, 320)",
               "Scale Zoom tinggi telur ~416px",
               "Kanvas normalisasi hitam 640x640"],
              "#FFFFFF", "#0284C7", title_color="#0C4A6E", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 21, 46, 21, 42, color="#16A34A", lw=2)

    # Col 2: Feature Extraction & Defect Detection (x=42 to 78)
    draw_card(ax, 42, 46, 36, 34,
              "TAHAP 3A: GEOMETRI & BOBOT",
              "OpenCV Morphology",
              ["Fitting elips kontur cangkang",
               "Sumbu mayor (L) & minor (W) mm",
               "Indeks bentuk: ESI = (W/L) x 100%",
               "Estimasi volume: V = (π/6)·L·W²",
               "Estimasi bobot: m = V x 1.035 g",
               "Standarisasi ukuran bobot SNI"],
              "#FFFFFF", "#D97706", title_color="#78350F", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_card(ax, 42, 6, 36, 36,
              "TAHAP 3B: DETEKSI CACAT AI",
              "YOLOv8-seg + Consensus",
              ["Segmentasi retak kerabang (cracked)",
               "Segmentasi noda kotoran (dirt)",
               "Filter spasial batas cangkang",
               "NMS pembersihan box bertumpuk",
               "Verifikasi fraktur fisik (OpenCV)",
               "Mapping koordinat ke citra asli"],
              "#FFFFFF", "#E11D48", title_color="#881337", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 38, 24, 42, 60, label="Kanvas 640x640", color="#0284C7", lw=1.8)
    draw_arrow(ax, 38, 24, 42, 24, label="Kanvas 640x640", color="#0284C7", lw=1.8)

    # Col 3: Decision Engine SNI (x=82 to 118)
    draw_card(ax, 82, 16, 36, 64,
              "TAHAP 4: DECISION ENGINE MUTU",
              "Standar Nasional Indonesia (SNI 3926:2023)",
              ["Evaluasi Hasil Deteksi & Geometri:",
               "------------------------------------",
               "HIERARKI KEPUTUSAN (3 JALUR):",
               "• Grade A (Mutu I) -> Gate 1",
               "• Grade B (Mutu II) -> Gate 2",
               "• Grade C (Reject: Mutu III SNI & Retak)",
               "------------------------------------",
               "KLASIFIKASI BENTUK (SI SNI):",
               "• Normal (72-76%), Abnormal (<72%/>76%)",
               "------------------------------------",
               "KLASIFIKASI BOBOT (PASAL 4.2):",
               "• Kecil (<50g) | Sedang | Besar (>60g)"],
              "#FFFFFF", "#059669", title_color="#064E3B", text_color="#1F2937", title_size=10.5, sub_size=9, bullet_size=8)

    draw_arrow(ax, 78, 60, 82, 50, color="#D97706", lw=1.8)
    draw_arrow(ax, 78, 24, 82, 35, color="#E11D48", lw=1.8)

    # Col 4: Dual Output Execution (x=122 to 156)
    draw_card(ax, 122, 46, 34, 34,
              "TAHAP 5A: AUDIT GEMINI LLM",
              "Google Gemini (gemini-3.5-flash)",
              ["Pembangkitan narasi audit formal",
               "Penjelasan justifikasi ilmiah SNI",
               "Rujukan pasal SNI 3926:2023",
               "Tampil di dashboard web Vue.js",
               "Dukungan chatbot interaktif"],
              "#FFFFFF", "#CA8A04", title_color="#713F12", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_card(ax, 122, 6, 34, 36,
              "TAHAP 5B: SORTIR MEKANIKAL",
              "Firebase Realtime DB & ESP32",
              ["Sync payload: /current_sorting",
               "Node: {gate, grade, confidence}",
               "ESP32 membaca instruksi via WiFi",
               "Memicu Servo Gate Konveyor:",
               " • Gate 1 -> Jalur Grade A (Mutu I)",
               " • Gate 2 -> Jalur Grade B (Mutu II)",
               " • Gate 3 -> Jalur Grade C (Reject)"],
              "#FFFFFF", "#4F46E5", title_color="#312E81", text_color="#1F2937", title_size=10, sub_size=8.5, bullet_size=8)

    draw_arrow(ax, 118, 52, 122, 62, label="Vektor Grading", color="#059669", lw=1.8)
    draw_arrow(ax, 118, 30, 122, 24, label="Instruksi Gate", color="#059669", lw=1.8)

    out_file = os.path.join(OUT_DIR, "diagram_pipeline_e2e_landscape_ppt.png")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, facecolor='#FFFFFF', edgecolor='none', bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {out_file}")

# =============================================================================
# 5. CREATE WORD DOCUMENT (.DOCX) - PORTRAIT A4 MODE
# =============================================================================
def generate_word_document():
    import docx
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = docx.Document()
    
    section = doc.sections[0]
    section.page_width = Inches(8.27)
    section.page_height = Inches(11.69)
    section.top_margin = Inches(0.8)
    section.bottom_margin = Inches(0.8)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    def add_title(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(18)
        run.font.bold = True
        run.font.color.rgb = RGBColor(15, 23, 42)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(4)

    def add_subtitle(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(11)
        run.font.italic = True
        run.font.color.rgb = RGBColor(71, 85, 105)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(16)

    def add_heading1(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(14)
        run.font.bold = True
        run.font.color.rgb = RGBColor(30, 58, 138)
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(4)

    def add_body(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.font.name = 'Calibri'
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(31, 41, 55)
        p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.line_spacing = 1.15

    add_title("DOKUMENTASI ARSITEKTUR & PIPELINE SISTEM")
    add_subtitle("Sistem Pemilah & Penilai Mutu Telur Konsumsi Otomatis (SNI 3926:2023)")

    add_heading1("1. Diagram Arsitektur Sistem Menyeluruh (Entire System Architecture)")
    add_body("Diagram di bawah ini menyajikan seluruh arsitektur sistem secara menyeluruh dengan format poin-poin ringkas, memetakan hubungan antara sensor kamera, dashboard web Vue.js, backend Flask REST API, OpenCV, YOLOv8-seg, Decision Engine SNI, Google Gemini LLM, hingga aktuator servo konveyor ESP32:")

    img1_path = os.path.join(OUT_DIR, "diagram_entire_system_portrait_word.png")
    if os.path.exists(img1_path):
        p_img = doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.space_after = Pt(4)
        doc.add_picture(img1_path, width=Inches(6.6))
        
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap = p_cap.add_run("Gambar 1. Arsitektur Sistem Menyeluruh (Entire System Architecture) Berbasis SNI 3926:2023")
        r_cap.font.name = 'Calibri'
        r_cap.font.size = Pt(9)
        r_cap.font.bold = True
        r_cap.font.color.rgb = RGBColor(71, 85, 105)

    doc.add_page_break()

    add_heading1("2. Ringkasan Poin-Poin Komponen Arsitektur")
    add_body("Sistem terbagi ke dalam 5 lapisan hierarkis utama dengan fungsi spesifik:")
    add_body("• Layer 1 (Sensor & Input): Kamera industri untuk akuisisi citra cangkang telur format RGB.")
    add_body("• Layer 2 (Frontend UI): Dashboard web Vue.js 3 untuk kontrol kamera, visualisasi bounding box, tampilan metrik ESI/bobot, dan chatbot asisten mutu.")
    add_body("• Layer 3 (Computing Backend - Flask REST API):")
    add_body("   - OpenCV: Normalisasi canvas hitam 640x640, fitting elips sumbu L & W, kalkulasi ESI, serta estimasi bobot fisik.")
    add_body("   - YOLOv8-seg: Segmentasi piksel retak (cracked) dan noda (dirt) dengan filter spasial cangkang dan konfirmasi fraktur fisik.")
    add_body("   - Decision Engine: Evaluasi hierarki mutu SNI 3926:2023 menjadi Grade A (Mutu I), Grade B (Mutu II), dan Grade C (Reject, mencakup Mutu III SNI & kerabang retak).")
    add_body("• Layer 4 (Cloud LLM Auditor): Google Gemini (gemini-3.5-flash) untuk generasi narasi laporan audit resmi dan layanan chatbot interaktif.")
    add_body("• Layer 5 (IoT & Aktuator Konveyor): Sinkronisasi real-time Firebase Realtime DB ke mikrokontroler ESP32 untuk penggerak servo gate pemilah fisik.")

    add_heading1("3. Diagram Pipeline Alur Data End-to-End")
    add_body("Diagram alur proses linier dari hulu ke hilir sejak telur memasuki bilik inspeksi kamera hingga telur diarahkan ke rak penampungan sesuai grade mutu:")

    img2_path = os.path.join(OUT_DIR, "diagram_pipeline_e2e_portrait_word.png")
    if os.path.exists(img2_path):
        p_img2 = doc.add_paragraph()
        p_img2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img2.paragraph_format.space_after = Pt(4)
        doc.add_picture(img2_path, width=Inches(6.6))
        
        p_cap2 = doc.add_paragraph()
        p_cap2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r_cap2 = p_cap2.add_run("Gambar 2. Diagram Alur Proses End-to-End Sistem Inspeksi Telur Ayam (SNI 3926:2023)")
        r_cap2.font.name = 'Calibri'
        r_cap2.font.size = Pt(9)
        r_cap2.font.bold = True
        r_cap2.font.color.rgb = RGBColor(71, 85, 105)

    doc_out = os.path.join(OUT_DIR, "Laporan_Arsitektur_dan_Pipeline_Sistem.docx")
    doc.save(doc_out)
    print(f"Generated Word Document: {doc_out}")

# =============================================================================
# 6. CREATE POWERPOINT PRESENTATION (.PPTX) - WIDESCREEN 16:9 LANDSCAPE MODE
# =============================================================================
def generate_ppt_presentation():
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    blank_layout = prs.slide_layouts[6]

    # --- SLIDE 1: Title Slide ---
    slide1 = prs.slides.add_slide(blank_layout)
    tb1 = slide1.shapes.add_textbox(Inches(1.0), Inches(2.2), Inches(11.333), Inches(3.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    
    p1 = tf1.paragraphs[0]
    p1.text = "ARSITEKTUR & PIPELINE SISTEM SORTIR TELUR SNI 3926:2023"
    p1.font.name = 'Calibri'
    p1.font.size = Pt(28)
    p1.font.bold = True
    p1.font.color.rgb = RGBColor(15, 23, 42)
    p1.alignment = PP_ALIGN.CENTER
    
    p2 = tf1.add_paragraph()
    p2.text = "Integrasi Kamera, OpenCV Vision, YOLOv8-seg, Google Gemini LLM & IoT Konveyor ESP32"
    p2.font.name = 'Calibri'
    p2.font.size = Pt(15)
    p2.font.italic = True
    p2.font.color.rgb = RGBColor(71, 85, 105)
    p2.alignment = PP_ALIGN.CENTER

    # --- SLIDE 2: Diagram 1 Landscape (Entire System Architecture) ---
    slide2 = prs.slides.add_slide(blank_layout)
    tb2 = slide2.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.8))
    tf2 = tb2.text_frame
    p2_title = tf2.paragraphs[0]
    p2_title.text = "Arsitektur Sistem Menyeluruh (Entire System Architecture)"
    p2_title.font.name = 'Calibri'
    p2_title.font.size = Pt(20)
    p2_title.font.bold = True
    p2_title.font.color.rgb = RGBColor(30, 58, 138)
    
    img1_ppt = os.path.join(OUT_DIR, "diagram_entire_system_landscape_ppt.png")
    if os.path.exists(img1_ppt):
        slide2.shapes.add_picture(img1_ppt, Inches(0.8), Inches(1.2), width=Inches(11.733))

    # --- SLIDE 3: Diagram 2 Landscape (End-to-End Pipeline) ---
    slide3 = prs.slides.add_slide(blank_layout)
    tb3 = slide3.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.8))
    tf3 = tb3.text_frame
    p3_title = tf3.paragraphs[0]
    p3_title.text = "Pipeline End-to-End Alur Data & Proses Inspeksi"
    p3_title.font.name = 'Calibri'
    p3_title.font.size = Pt(20)
    p3_title.font.bold = True
    p3_title.font.color.rgb = RGBColor(6, 78, 59)
    
    img2_ppt = os.path.join(OUT_DIR, "diagram_pipeline_e2e_landscape_ppt.png")
    if os.path.exists(img2_ppt):
        slide3.shapes.add_picture(img2_ppt, Inches(0.8), Inches(1.2), width=Inches(11.733))

    # --- SLIDE 4: Poin-Poin Ringkas Keunggulan Sistem ---
    slide4 = prs.slides.add_slide(blank_layout)
    tb4 = slide4.shapes.add_textbox(Inches(1.0), Inches(0.8), Inches(11.3), Inches(6.0))
    tf4 = tb4.text_frame
    
    p4_title = tf4.paragraphs[0]
    p4_title.text = "Poin-Poin Utama Keunggulan Sistem"
    p4_title.font.name = 'Calibri'
    p4_title.font.size = Pt(22)
    p4_title.font.bold = True
    p4_title.font.color.rgb = RGBColor(15, 23, 42)
    
    bullets = [
        "Kolaborasi OpenCV & YOLOv8: Pengukuran geometri fisik (ESI & bobot) + segmentasi cacat kerabang.",
        "Verifikasi Fraktur Fisik (Consensus): Menghilangkan false alarm pantulan cahaya lampu (specular glare).",
        "Standarisasi Mutu SNI 3926:2023: Pemilahan objektif ke Grade A (Mutu I), Grade B (Mutu II), dan Grade C (Reject).",
        "Explainable AI Google Gemini: Menyajikan laporan naratif audit mutu transparan dan chatbot asisten SNI.",
        "Mekanikal Otomatis Real-Time: Sinkronisasi instan via Firebase RTDB ke mikrokontroler ESP32 servo gate."
    ]
    for b in bullets:
        pb = tf4.add_paragraph()
        pb.text = f"✔  {b}"
        pb.font.name = 'Calibri'
        pb.font.size = Pt(14)
        pb.font.color.rgb = RGBColor(51, 65, 85)
        pb.space_before = Pt(12)

    ppt_out = os.path.join(OUT_DIR, "Slide_Presentasi_Diagram_Sistem.pptx")
    prs.save(ppt_out)
    print(f"Generated PowerPoint Presentation: {ppt_out}")

if __name__ == "__main__":
    print("Generating Concise Bullet-Point High-Res Diagrams (100% White Background)...")
    generate_diagram1_portrait()
    generate_diagram1_landscape()
    generate_diagram2_portrait()
    generate_diagram2_landscape()
    
    print("\nUpdating Documents (.docx & .pptx)...")
    generate_word_document()
    generate_ppt_presentation()
    print("\nALL CONCISE DIAGRAMS COMPLETED SUCCESSFULLY!")
