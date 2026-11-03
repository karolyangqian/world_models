import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_robot_system_diagram(output_pdf="latex/figures/robot_system_architecture.pdf", output_png="latex/figures/robot_system_architecture.png"):
    fig, ax = plt.subplots(figsize=(18.2, 7.6), dpi=300)
    ax.set_xlim(-0.6, 18.6)
    ax.set_ylim(-0.9, 7.5)
    ax.axis("off")

    # Font styling
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["font.family"] = "sans-serif"

    # Color Palette matching pastel theme
    c_blue_fill = "#E3F2FD"
    c_blue_edge = "#1976D2"
    c_green_fill = "#E8F5E9"
    c_green_edge = "#2E7D32"
    c_coral_fill = "#FFEBEE"
    c_coral_edge = "#C62828"
    c_teal_fill = "#E0F2F1"
    c_teal_edge = "#00695C"
    c_purple_fill = "#F3E5F5"
    c_purple_edge = "#7B1FA2"
    c_grey_fill = "#ECEFF1"
    c_grey_edge = "#546E7A"

    def draw_box(x, y, w, h, fill_color, edge_color, title, subtitle="", round_radius=0.10, title_color="#111111", subtitle_color="#444444", lw=2.0, dashed=False, title_y_offset=0.22, subtitle_y_offset=-0.22, title_size=10.5, subtitle_size=8.4):
        ls = "--" if dashed else "-"
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.04,rounding_size={round_radius}",
            facecolor=fill_color, edgecolor=edge_color, linewidth=lw, linestyle=ls
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w/2, y + h/2 + title_y_offset, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)
            ax.text(x + w/2, y + h/2 + subtitle_y_offset, subtitle, ha="center", va="center", fontsize=subtitle_size, color=subtitle_color)
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=title_size, fontweight="bold", color=title_color)

    def draw_arrow(x1, y1, x2, y2, color="#333333", style="->", lw=2.0, dashed=False, label="", label_pos="top", font_size=8.5, offset=0.22):
        ls = "--" if dashed else "-"
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=3, shrinkB=3)
        )
        if label:
            dy = offset if label_pos == "top" else -offset
            ax.text((x1 + x2)/2, (y1 + y2)/2 + dy, label, ha="center", va="center", fontsize=font_size, fontweight="bold", color=color)

    # ================= 1. COLUMN SECTION TITLES =================
    ax.text(2.0, 7.1, "Layer 1: Sensor & Persepsi", fontsize=12.5, fontweight="bold", color="#1565C0", ha="center")
    ax.text(6.6, 7.1, "Layer 2: Navigasi Global (Nav2)", fontsize=12.5, fontweight="bold", color="#6A1B9A", ha="center")
    ax.text(11.5, 7.1, "Layer 3: World Model (Local Control)", fontsize=12.5, fontweight="bold", color="#C62828", ha="center")
    ax.text(16.5, 7.1, "Layer 4: Aktuasi & Sasis Mecanum", fontsize=12.5, fontweight="bold", color="#2E7D32", ha="center")

    # ================= 2. LAYER 1: SENSORS (Left Column, x=0.2..3.8) =================
    # Top: SLAMTEC 2D LiDAR (y=4.5..5.9, center y=5.2) -> connects to Nav2 Costmap
    draw_box(0.2, 4.5, 3.6, 1.4, c_blue_fill, c_blue_edge, "LiDAR 2D SLAMTEC", "Pemetaan Jarak Rintangan\n(2D Laser Scan)")
    
    # Middle: Orbbec Astra RGB Camera (y=2.5..3.9, center y=3.2) -> connects to World Model
    draw_box(0.2, 2.5, 3.6, 1.4, c_blue_fill, c_blue_edge, "Kamera Orbbec Astra", "Citra RGB Visual Onboard\n($o_t \\in \\mathbb{R}^{64\\times 64\\times 3}$)")
    
    # Bottom: Encoders & IMU (y=0.5..1.9, center y=1.2) -> connects to World Model & Nav2
    draw_box(0.2, 0.5, 3.6, 1.4, c_blue_fill, c_blue_edge, "Encoder Roda & IMU", "Odometri & Kecepatan Robot\n($v_t = [v_x, v_y, \\omega_z]$)")

    # ================= 3. LAYER 2: GLOBAL PLANNING (NAV2) (x=4.8..8.4, y=3.7..6.5) =================
    # Top input to Nav2: Target Goal (y=5.85..6.5)
    draw_box(5.0, 5.85, 3.4, 0.65, c_grey_fill, c_grey_edge, "Target Misi Otonom", "Tujuan Global $(x_g, y_g)$", round_radius=0.06, title_y_offset=0.10, subtitle_y_offset=-0.12, title_size=8.5, subtitle_size=7.0)

    # Nav2 Container Box (y=3.5..5.7)
    box_nav2 = patches.FancyBboxPatch(
        (4.8, 3.5), 3.8, 2.2,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=c_purple_fill, edgecolor=c_purple_edge, linewidth=2.2
    )
    ax.add_patch(box_nav2)
    ax.text(6.7, 5.45, "ROS 2 Nav2 Navigation Stack", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#4A148C")

    # Inside Nav2: Costmap and Path Planner
    draw_box(5.1, 4.45, 3.2, 0.85, "#FFFFFF", c_purple_edge, "2D Global Costmap", "Peta Okupansi Berbasis LiDAR", round_radius=0.06, title_y_offset=0.14, subtitle_y_offset=-0.14, title_size=9.5, subtitle_size=7.5)
    draw_box(5.1, 3.55, 3.2, 0.80, "#FFFFFF", c_purple_edge, "Global Path Planner", "Pencarian Rute (Smac/NavFn)", round_radius=0.06, title_y_offset=0.14, subtitle_y_offset=-0.14, title_size=9.5, subtitle_size=7.5)

    # Connections to/within Nav2
    draw_arrow(6.7, 5.85, 6.7, 5.3, color="#546E7A", lw=1.6)
    draw_arrow(3.8, 5.2, 4.8, 5.2, color="#1976D2", lw=2.0, label="2D Scan", font_size=8.0, offset=0.20)
    draw_arrow(6.7, 4.45, 6.7, 4.35, color="#6A1B9A", lw=1.6)

    # ================= 4. LAYER 3: ACTION-CONDITIONED WORLD MODEL (x=9.3..13.7, y=0.5..6.5) =================
    box_wm = patches.FancyBboxPatch(
        (9.3, 0.5), 4.4, 6.0,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor=c_coral_fill, edgecolor=c_coral_edge, linewidth=2.8
    )
    ax.add_patch(box_wm)
    # Container Header
    ax.text(11.5, 6.2, "ACTION-CONDITIONED WORLD MODEL", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#B71C1C")
    ax.text(11.5, 5.85, "(Abstraksi Kontroler Lokal & Safety Shield Visual)", ha="center", va="center", fontsize=8.6, fontstyle="italic", color="#C62828")

    # Three Internal Processing Cards
    # Card 1: Conv-VAE (center y=4.9)
    draw_box(9.6, 4.3, 3.8, 1.25, "#FFFFFF", c_coral_edge, "1. Persepsi Visual (Conv-VAE)", "Kompresi Gambar Citra: $o_t \\to z_t \\in \\mathbb{R}^{64}$\n(Ekstraksi Fitur Rintangan Spasial)", round_radius=0.06, title_y_offset=0.22, subtitle_y_offset=-0.22, title_size=10.0, subtitle_size=7.8)
    
    # Card 2: Dynamics GRU (center y=3.3)
    draw_box(9.6, 2.6, 3.8, 1.45, "#FFFFFF", c_coral_edge, "2. Dinamika Rekuren (GRU)", "Inti Prediksi Laten: $\\hat{z}_{t+1} = z_t + \\Delta z_t(a_t)$\nInput Aksi Holonomik: $a_t = [v_x, v_y, \\omega_z]^\\top$\nMemori Inersia & Momentum: $h_t \\in \\mathbb{R}^{256}$", round_radius=0.06, title_y_offset=0.34, subtitle_y_offset=-0.18, title_size=10.0, subtitle_size=7.8)
    
    # Card 3: MPC & Collision Head (center y=1.65)
    draw_box(9.6, 1.0, 3.8, 1.35, "#FFFFFF", c_coral_edge, "3. Evaluasi MPC & Tabrakan", "Prediksi Risiko Benturan: $\\hat{c}_{t+k} \\in [0, 1]$\nSimulasi Lookahead Cepat ($H \\leq 5$, 0.5 detik)\nOptimasi Lintasan Murni di Ruang Laten", round_radius=0.06, title_y_offset=0.28, subtitle_y_offset=-0.20, title_size=10.0, subtitle_size=7.8)

    # Connections into World Model
    # 1. Nav2 Global Path Planner to World Model (Global Path / Nominal Action a_nom)
    draw_arrow(8.6, 3.95, 9.3, 3.95, color="#6A1B9A", lw=2.2, label="Jalur Global\n($a_{nom}$)", label_pos="top", font_size=7.5, offset=0.25)
    
    # 2. Camera RGB to World Model (passes below Nav2 box cleanly with label below arrow)
    draw_arrow(3.8, 3.1, 9.3, 3.1, color="#1976D2", lw=2.4, label="Citra RGB Kamera Onboard ($o_t$)", label_pos="bottom", font_size=8.2, offset=0.24)
    
    # 3. Odometry to World Model & Nav2
    # Odometry straight into World Model
    draw_arrow(3.8, 1.2, 9.3, 1.2, color="#00695C", lw=2.0, label="Umpan Balik Kecepatan ($v_t$)", label_pos="bottom", font_size=8.2, offset=0.24)
    # Odometry slanted up to Nav2
    draw_arrow(3.8, 1.6, 4.8, 3.7, color="#00695C", lw=1.6, dashed=True)
    ax.text(4.25, 2.7, "Odom", fontsize=7.5, fontweight="bold", color="#00695C", rotation=40)

    # Internal World Model flow (dashed downward arrows between cards)
    draw_arrow(11.5, 4.3, 11.5, 4.05, color="#C62828", lw=1.8, label="$z_t$", label_pos="top", font_size=7.5, offset=0.18)
    draw_arrow(11.5, 2.6, 11.5, 2.35, color="#C62828", lw=1.8, label="$\\hat{z}_{t+k}$", label_pos="top", font_size=7.5, offset=0.18)

    # ================= 5. LAYER 4: ACTUATION & JETAUTO PLATFORM (x=14.7..18.3) =================
    # STM32 Microcontroller (y=4.1..6.5, center y=5.3)
    draw_box(14.7, 4.1, 3.5, 2.4, c_green_fill, c_green_edge, "Mikrokontroler STM32", "Pengendali Tingkat Rendah\nKinematika Balik Mecanum:\n$[v_x, v_y, \\omega_z] \\to [\\omega_1, \\omega_2, \\omega_3, \\omega_4]$\nClosed-Loop PID Motor (100 Hz)", round_radius=0.12, title_y_offset=0.55, subtitle_y_offset=-0.20, title_size=10.5, subtitle_size=8.0)

    # JetAuto AMR Chassis & 4 Mecanum Wheels (y=0.8..3.0, center y=1.9)
    draw_box(14.7, 0.8, 3.5, 2.2, c_teal_fill, c_teal_edge, "Sasis Robot Hiwonder JetAuto", "4 Roda Mecanum Holonomik\nTranslasi Bebas ($v_x, v_y$) & Yaw ($\\omega_z$)\nIntegrasi Fisik Lingkungan Nyata", round_radius=0.12, title_y_offset=0.45, subtitle_y_offset=-0.20, title_size=10.5, subtitle_size=8.0)

    # CRUCIAL OUTPUT ARROW: World Model to STM32 (x=13.7 to 14.7 at y=5.3)
    draw_arrow(13.7, 5.3, 14.7, 5.3, color="#B71C1C", lw=2.6, label="Aksi Aman $a^*_t$\n$[v_x, v_y, \\omega_z]^\\top$", label_pos="top", font_size=7.8, offset=0.30)

    # STM32 down to Chassis (y=4.1 down to 3.0)
    draw_arrow(16.45, 4.1, 16.45, 3.0, color="#2E7D32", lw=2.4)
    ax.text(16.65, 3.55, "Target RPM 4 Motor", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#2E7D32")

    # ================= 6. CLOSED-LOOP ENVIRONMENT FEEDBACK =================
    fb_y = -0.55
    ax.plot([16.45, 16.45, -0.2, -0.2, 0.2], [0.8, fb_y, fb_y, 3.2, 3.2], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 3.2), xytext=(-0.2, 3.2), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))
    
    # Also feed into LiDAR and Odometry
    ax.plot([-0.2, 0.2], [5.2, 5.2], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 5.2), xytext=(-0.2, 5.2), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))
    ax.plot([-0.2, 0.2], [1.2, 1.2], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 1.2), xytext=(-0.2, 1.2), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))

    ax.text(8.5, fb_y + 0.18, "Loop Tertutup: Pergerakan Fisik Robot Mengubah Lingkungan dan Memperbarui Pengamatan Semua Sensor", 
            ha="center", va="center", fontsize=8.8, fontstyle="italic", color="#37474F", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_png, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Generated {output_pdf} and {output_png} successfully.")

if __name__ == "__main__":
    create_robot_system_diagram()
