import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_robot_system_diagram(output_pdf="latex/figures/robot_system_architecture.pdf", output_png="latex/figures/robot_system_architecture.png"):
    fig, ax = plt.subplots(figsize=(20.0, 8.8), dpi=300)
    ax.set_xlim(-0.8, 20.6)
    ax.set_ylim(-1.0, 7.8)
    ax.axis("off")

    # Font styling
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["font.family"] = "sans-serif"

    # Color Palette matching soft pastel theme with crisp borders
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

    def draw_box(x, y, w, h, fill_color, edge_color, title, subtitle="", round_radius=0.10, 
                 title_color="#111111", subtitle_color="#444444", lw=2.0, dashed=False, 
                 title_y_offset=0.22, subtitle_y_offset=-0.22, title_size=10.5, subtitle_size=8.2):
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

    def draw_arrow(x1, y1, x2, y2, color="#333333", style="->", lw=2.0, dashed=False, label="", label_pos="top", font_size=8.5, offset=0.25):
        ls = "--" if dashed else "-"
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=3, shrinkB=3)
        )
        if label:
            dy = offset if label_pos == "top" else -offset
            ax.text((x1 + x2)/2, (y1 + y2)/2 + dy, label, ha="center", va="center", fontsize=font_size, fontweight="bold", color=color)

    # ================= 1. COLUMN SECTION TITLES =================
    ax.text(2.0, 7.35, "Layer 1: Sensors & Perception", fontsize=12.5, fontweight="bold", color="#1565C0", ha="center")
    ax.text(6.9, 7.35, "Layer 2: Global Navigation (Nav2)", fontsize=12.5, fontweight="bold", color="#6A1B9A", ha="center")
    ax.text(12.7, 7.35, "Layer 3: Action-Conditioned World Model", fontsize=12.5, fontweight="bold", color="#C62828", ha="center")
    ax.text(18.5, 7.35, "Layer 4: Actuation & Mecanum Chassis", fontsize=12.5, fontweight="bold", color="#2E7D32", ha="center")

    # ================= 2. LAYER 1: SENSORS (x=0.2..3.8, width=3.6) =================
    # Top: Orbbec Astra RGB Camera (y=4.60..6.05, center y=5.325) -> connects straight to Conv-VAE
    draw_box(0.2, 4.60, 3.6, 1.45, c_blue_fill, c_blue_edge, "Orbbec Astra RGB Camera", 
             "Front-Facing Visual Stream\n($o_t \\in \\mathbb{R}^{64\\times 64\\times 3}$)",
             title_y_offset=0.24, subtitle_y_offset=-0.22)
    
    # Middle: SLAMTEC 2D LiDAR (y=2.15..3.55, center y=2.85) -> connects straight to Nav2 Costmap
    draw_box(0.2, 2.15, 3.6, 1.40, c_blue_fill, c_blue_edge, "SLAMTEC 2D LiDAR", 
             "Planar Obstacle Scanning\n(2D Laser Rangefinder)",
             title_y_offset=0.24, subtitle_y_offset=-0.22)
    
    # Bottom: Encoders & IMU (y=0.60..1.95, center y=1.275) -> connects straight to World Model MPC / Dynamics
    draw_box(0.2, 0.60, 3.6, 1.35, c_blue_fill, c_blue_edge, "Wheel Encoders & IMU", 
             "Odometry & Velocity State\n($v_t = [v_x, v_y, \\omega_z]^\\top$)",
             title_y_offset=0.24, subtitle_y_offset=-0.22)

    # ================= 3. LAYER 2: GLOBAL PLANNING (NAV2) (x=5.2..8.6, width=3.4) =================
    # Mission Target Goal (y=3.65..4.20)
    draw_box(5.4, 3.65, 3.0, 0.55, c_grey_fill, c_grey_edge, "Autonomous Mission Goal", "Target Global Pose $(x_g, y_g)$", 
             round_radius=0.06, title_y_offset=0.09, subtitle_y_offset=-0.11, title_size=8.5, subtitle_size=7.2)

    # Nav2 Container Box (y=1.45..3.45, height=2.00)
    box_nav2 = patches.FancyBboxPatch(
        (5.2, 1.45), 3.4, 2.00,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=c_purple_fill, edgecolor=c_purple_edge, linewidth=2.2
    )
    ax.add_patch(box_nav2)
    ax.text(6.9, 3.25, "ROS 2 Nav2 Navigation Stack", ha="center", va="center", fontsize=9.8, fontweight="bold", color="#4A148C")

    # Inside Nav2: Costmap and Path Planner with generous spacing
    draw_box(5.4, 2.50, 3.0, 0.60, "#FFFFFF", c_purple_edge, "2D Global Costmap", "LiDAR Occupancy Grid", 
             round_radius=0.06, title_y_offset=0.10, subtitle_y_offset=-0.11, title_size=9.0, subtitle_size=7.2)
    draw_box(5.4, 1.62, 3.0, 0.60, "#FFFFFF", c_purple_edge, "Global Path Planner", "Smac / NavFn Route Search", 
             round_radius=0.06, title_y_offset=0.10, subtitle_y_offset=-0.11, title_size=9.0, subtitle_size=7.2)

    # Connections to/within Nav2
    # Goal down into Nav2
    draw_arrow(6.9, 3.65, 6.9, 3.45, color="#546E7A", lw=1.6)
    # LiDAR straight into Nav2 2D Costmap (y=2.80)
    draw_arrow(3.8, 2.80, 5.4, 2.80, color="#1976D2", lw=2.0, label="2D Laser Scan", label_pos="top", font_size=8.0, offset=0.22)
    # Costmap down into Path Planner (clean 0.28 unit gap)
    draw_arrow(6.9, 2.50, 6.9, 2.22, color="#6A1B9A", lw=1.5)

    # ================= 4. LAYER 3: ACTION-CONDITIONED WORLD MODEL (x=10.3..15.1, width=4.8) =================
    box_wm = patches.FancyBboxPatch(
        (10.3, 0.55), 4.8, 6.30,
        boxstyle="round,pad=0.05,rounding_size=0.18",
        facecolor=c_coral_fill, edgecolor=c_coral_edge, linewidth=2.8
    )
    ax.add_patch(box_wm)
    # Container Header
    ax.text(12.7, 6.55, "ACTION-CONDITIONED WORLD MODEL", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#B71C1C")
    ax.text(12.7, 6.22, "(Local Controller & Visual Safety Shield Abstraction)", ha="center", va="center", fontsize=8.6, fontstyle="italic", color="#C62828")

    # Three Internal Processing Cards (width=4.2, x=10.6)
    # Card 1: Conv-VAE (y=4.70..5.95, center y=5.325)
    draw_box(10.6, 4.70, 4.2, 1.25, "#FFFFFF", c_coral_edge, "1. Visual Perception (Conv-VAE)", 
             "Spatial Compression: $o_t \\to z_t \\in \\mathbb{R}^{64}$\n(Geometric Obstacle Feature Extraction)", 
             round_radius=0.06, title_y_offset=0.22, subtitle_y_offset=-0.22, title_size=10.0, subtitle_size=7.8)
    
    # Card 2: Dynamics GRU (y=2.85..4.30, center y=3.575)
    draw_box(10.6, 2.85, 4.2, 1.45, "#FFFFFF", c_coral_edge, "2. Recurrent Dynamics (GRU)", 
             "Latent Transition Core: $\\hat{z}_{t+1} = z_t + \\Delta z_t(a_t)$\nHolonomic Action: $a_t = [v_x, v_y, \\omega_z]^\\top$\nInertial & Momentum Memory: $h_t \\in \\mathbb{R}^{256}$", 
             round_radius=0.06, title_y_offset=0.34, subtitle_y_offset=-0.18, title_size=10.0, subtitle_size=7.8)
    
    # Card 3: MPC & Collision Head (y=0.90..2.35, center y=1.625)
    draw_box(10.6, 0.90, 4.2, 1.45, "#FFFFFF", c_coral_edge, "3. Foresight Evaluation & MPC", 
             "Collision Risk Prediction: $\\hat{c}_{t+k} \\in [0, 1]$\nFast Lookahead Rollout ($H \\leq 5$, 0.5 s)\nLatent Optimization & Trajectory Shielding", 
             round_radius=0.06, title_y_offset=0.32, subtitle_y_offset=-0.18, title_size=10.0, subtitle_size=7.8)

    # Connections into World Model
    # 1. Camera RGB passes cleanly ABOVE Nav2 directly into Conv-VAE (straight horizontal at y=5.325)
    draw_arrow(3.8, 5.325, 10.6, 5.325, color="#1976D2", lw=2.4, 
               label="Onboard Visual Stream ($o_t$)", label_pos="top", font_size=8.2, offset=0.22)
    
    # 2. Nav2 Global Path Planner to World Model (straight horizontal at y=1.92 entering Card 3)
    draw_arrow(8.6, 1.92, 10.6, 1.92, color="#6A1B9A", lw=2.2, 
               label="Nominal Action ($a_{\\mathrm{nom}}$)", label_pos="top", font_size=7.8, offset=0.24)
    
    # 3. Odometry passes cleanly BELOW Nav2 directly into World Model Card 3 (straight horizontal at y=1.275)
    draw_arrow(3.8, 1.275, 10.6, 1.275, color="#00695C", lw=2.0, 
               label="Velocity Feedback ($v_t$)", label_pos="bottom", font_size=8.2, offset=0.25)

    # Internal World Model flow (downward arrows between cards, centered at x=12.7)
    draw_arrow(12.7, 4.70, 12.7, 4.30, color="#C62828", lw=1.8)
    ax.text(13.1, 4.50, "$z_t$", fontsize=8.0, fontweight="bold", color="#C62828")
    draw_arrow(12.7, 2.85, 12.7, 2.35, color="#C62828", lw=1.8)
    ax.text(13.25, 2.60, "$\\hat{z}_{t+k}$", fontsize=8.0, fontweight="bold", color="#C62828")

    # Internal signal flow from Card 3 (MPC Safe Action) up to Output Port (clean solid line without duplicate tip)
    ax.plot([14.8, 14.95, 14.95, 15.1], [1.625, 1.625, 5.25, 5.25], color="#B71C1C", linestyle="-", linewidth=2.0)

    # ================= 5. LAYER 4: ACTUATION & JETAUTO PLATFORM (x=16.8..20.2, width=3.4) =================
    # STM32 Microcontroller (y=4.10..6.40, center y=5.25)
    draw_box(16.8, 4.10, 3.4, 2.30, c_green_fill, c_green_edge, "STM32 Microcontroller", 
             "Low-Level Motor Controller\nMecanum Inverse Kinematics:\n$[v_x, v_y, \\omega_z]^\\top \\to [\\omega_1, \\omega_2, \\omega_3, \\omega_4]$\nClosed-Loop Motor PID (100 Hz)", 
             round_radius=0.12, title_y_offset=0.55, subtitle_y_offset=-0.20, title_size=10.5, subtitle_size=7.8)

    # JetAuto AMR Chassis & 4 Mecanum Wheels (y=0.70..2.90, center y=1.80)
    draw_box(16.8, 0.70, 3.4, 2.20, c_teal_fill, c_teal_edge, "Hiwonder JetAuto AMR", 
             "4 Holonomic Mecanum Wheels\nOmnidirectional Motion ($v_x, v_y, \\omega_z$)\nPhysical Interaction with Arena", 
             round_radius=0.12, title_y_offset=0.45, subtitle_y_offset=-0.20, title_size=10.5, subtitle_size=8.0)

    # OUTPUT ARROW: World Model to STM32 (gap x=15.1..16.8 is 1.7 units wide!)
    # From World Model at y=5.25 into STM32 at y=5.25
    draw_arrow(15.1, 5.25, 16.8, 5.25, color="#B71C1C", lw=2.6, 
               label="Safe Action $a^*_t$\n$[v_x, v_y, \\omega_z]^\\top$", label_pos="top", font_size=8.0, offset=0.30)

    # STM32 down to Chassis (y=4.10 down to 2.90)
    draw_arrow(18.5, 4.10, 18.5, 2.90, color="#2E7D32", lw=2.4)
    ax.text(18.7, 3.50, "Target Motor RPM", ha="left", va="center", fontsize=8.0, fontweight="bold", color="#2E7D32")

    # ================= 6. CLOSED-LOOP ENVIRONMENT FEEDBACK =================
    fb_y = -0.55
    ax.plot([18.5, 18.5, -0.3, -0.3, 0.2], [0.70, fb_y, fb_y, 5.325, 5.325], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 5.325), xytext=(-0.3, 5.325), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))
    
    # Also feed into LiDAR and Odometry
    ax.plot([-0.3, 0.2], [2.85, 2.85], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 2.85), xytext=(-0.3, 2.85), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))
    ax.plot([-0.3, 0.2], [1.275, 1.275], color="#546E7A", linestyle="--", linewidth=1.8)
    ax.annotate("", xy=(0.2, 1.275), xytext=(-0.3, 1.275), arrowprops=dict(arrowstyle="->", color="#546E7A", lw=1.8))

    ax.text(9.5, fb_y + 0.18, "Closed-Loop Feedback: Physical Robot Motion Modifies Arena State and Updates Next Sensory Observations", 
            ha="center", va="center", fontsize=8.8, fontstyle="italic", color="#37474F", fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    fig.savefig(output_pdf, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(output_png, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print(f"Generated {output_pdf} and {output_png} successfully.")

if __name__ == "__main__":
    create_robot_system_diagram()
