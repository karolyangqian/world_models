import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path

def create_system_architecture_diagram(output_pdf="latex/figures/system_architecture.pdf", output_png="latex/figures/system_architecture.png"):
    fig, ax = plt.subplots(figsize=(18.5, 7.8), dpi=300)
    ax.set_xlim(-0.4, 18.8)
    ax.set_ylim(-0.8, 7.6)
    ax.axis("off")

    # Font styling
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["font.family"] = "sans-serif"

    # Color Palette matching user references (Soft Pastel + Crisp Border)
    c_blue_fill = "#E3F2FD"
    c_blue_edge = "#1976D2"
    c_green_fill = "#E8F5E9"
    c_green_edge = "#2E7D32"
    c_coral_fill = "#FFEBEE"
    c_coral_edge = "#C62828"
    c_teal_fill = "#E0F2F1"
    c_teal_edge = "#00695C"
    c_amber_fill = "#FFF3E0"
    c_amber_edge = "#EF6C00"
    c_purple_fill = "#F3E5F5"
    c_purple_edge = "#7B1FA2"

    def draw_trapezoid(x_left, y_bottom, width, h_left, h_right, fill_color, edge_color, label=""):
        if h_left > h_right: # Tapering to right (Encoder)
            y_bl = y_bottom
            y_tl = y_bottom + h_left
            y_br = y_bottom + (h_left - h_right) / 2
            y_tr = y_br + h_right
        else: # Expanding to right (Decoder)
            y_bl = y_bottom + (h_right - h_left) / 2
            y_tl = y_bl + h_left
            y_br = y_bottom
            y_tr = y_bottom + h_right

        verts = [(x_left, y_bl), (x_left + width, y_br), (x_left + width, y_tr), (x_left, y_tl), (x_left, y_bl)]
        codes = [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]
        path = Path(verts, codes)
        patch = patches.PathPatch(path, facecolor=fill_color, edgecolor=edge_color, linewidth=2.0)
        ax.add_patch(patch)
        if label:
            ax.text(x_left + width/2, y_bottom + max(h_left, h_right)/2, label, 
                    ha="center", va="center", fontsize=10.5, fontweight="bold", color="#111111", rotation=90)

    def draw_box(x, y, w, h, fill_color, edge_color, title, subtitle="", round_radius=0.08, title_color="#111111", subtitle_color="#444444"):
        box = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0.04,rounding_size={round_radius}",
            facecolor=fill_color, edgecolor=edge_color, linewidth=2.0
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(x + w/2, y + h/2 + 0.24, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_color)
            ax.text(x + w/2, y + h/2 - 0.22, subtitle, ha="center", va="center", fontsize=8.2, color=subtitle_color)
        else:
            ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=11, fontweight="bold", color=title_color)

    def draw_arrow(x1, y1, x2, y2, color="#333333", style="->", lw=2.0, dashed=False, label="", label_pos="top"):
        ls = "--" if dashed else "-"
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls, shrinkA=3, shrinkB=3)
        )
        if label:
            offset = 0.24 if label_pos == "top" else -0.24
            ax.text((x1 + x2)/2, (y1 + y2)/2 + offset, label, ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)

    # ================= 1. SECTION TITLES =================
    ax.text(2.6, 7.1, "Stage 1: Visual Perception (Conv-VAE)", fontsize=12.5, fontweight="bold", color="#1565C0", ha="center")
    ax.text(9.9, 7.1, "Stage 2: Latent Recurrent Dynamics", fontsize=12.5, fontweight="bold", color="#00695C", ha="center")
    ax.text(16.3, 7.1, "Stage 3: Grounded Foresight & MPC", fontsize=12.5, fontweight="bold", color="#6A1B9A", ha="center")

    # ================= 2. STAGE 1: OBSERVATION & CONV-VAE ENCODER =================
    # Input Observation o_t
    draw_box(0.0, 3.2, 1.3, 2.2, c_blue_fill, c_blue_edge, "$o_t$", "Astra RGB\n$64\\times 64\\times 3$")
    draw_arrow(1.3, 4.3, 1.8, 4.3)

    # Conv Encoder
    draw_trapezoid(1.8, 3.0, 1.1, 2.6, 1.4, c_green_fill, c_green_edge, "Encoder $E_\\phi$")

    # Encoder to mu and sigma
    draw_arrow(2.9, 4.6, 3.4, 4.9)
    draw_arrow(2.9, 4.0, 3.4, 3.7)

    draw_box(3.4, 4.5, 1.1, 0.8, c_green_fill, c_green_edge, "$\\mu_t$", "Mean $\\in \\mathbb{R}^{64}$")
    draw_box(3.4, 3.3, 1.1, 0.8, c_green_fill, c_green_edge, "$\\sigma_t$", "Std $\\in \\mathbb{R}^{64}$")

    # Reparameterization arrows into z_t
    draw_arrow(4.5, 4.9, 5.2, 4.5)
    draw_arrow(4.5, 3.7, 5.2, 4.1)

    # Latent state z_t
    draw_box(5.2, 3.4, 1.2, 1.7, c_coral_fill, c_coral_edge, "$z_t$", "Latent State\n$\\mathbb{R}^{64}$", title_color="#B71C1C")
    ax.text(5.8, 2.75, "$z_t = \\mu_t + \\sigma_t \\odot \\epsilon$\n$\\epsilon \\sim \\mathcal{N}(0, I)$", ha="center", va="center", fontsize=7.6, color="#555555")

    # Action a_t placed neatly below z_t
    draw_box(5.1, 0.7, 1.4, 1.6, c_amber_fill, c_amber_edge, "$a_t$", "Mecanum Action\n$[v_x, v_y, \\omega_z]^\\top \\in \\mathbb{R}^3$", title_color="#E65100")

    # ================= 3. STAGE 2: ACTION-CONDITIONED DYNAMICS CORE =================
    dyn_x = 7.1
    dyn_w = 5.7
    dyn_y = 1.3
    dyn_h = 4.7
    dynamics_container = patches.FancyBboxPatch(
        (dyn_x, dyn_y), dyn_w, dyn_h,
        boxstyle="round,pad=0.1,rounding_size=0.15",
        facecolor=c_teal_fill, edgecolor=c_teal_edge, linewidth=2.5
    )
    ax.add_patch(dynamics_container)
    ax.text(dyn_x + dyn_w/2, dyn_y + dyn_h - 0.35, "Action-Conditioned Transition Core ($T_\\theta$)", 
            ha="center", va="center", fontsize=11, fontweight="bold", color="#004D40")

    # Inputs into Transition Core
    # z_t goes horizontally into Feature Fusion
    draw_arrow(6.4, 4.25, dyn_x + 0.3, 4.25, color="#1565C0")
    # a_t enters Feature Fusion via smooth upward curve
    ax.annotate("", xy=(dyn_x + 0.3, 3.6), xytext=(6.5, 1.5),
                arrowprops=dict(arrowstyle="->", color="#EF6C00", lw=2.0, connectionstyle="arc3,rad=-0.12"))
    ax.text(6.85, 2.3, "$a_t$", fontsize=9.0, fontweight="bold", color="#EF6C00")

    # Block 1: Feature Fusion MLP
    draw_box(dyn_x + 0.3, 2.9, 1.5, 1.9, "#FFFFFF", c_teal_edge, "Fusion MLP", "Concat\n$[z_t \\parallel a_t] \\in \\mathbb{R}^{67}$\n$\\to \\mathbb{R}^{128}$")

    # Block 1 -> Block 2: Recurrent Memory (GRU)
    draw_arrow(dyn_x + 1.8, 3.85, dyn_x + 2.2, 3.85)
    draw_box(dyn_x + 2.2, 2.9, 1.5, 1.9, "#FFFFFF", c_teal_edge, "GRU Memory", "Recurrent Cell\n$h_t \\in \\mathbb{R}^{256}$")
    
    # Hidden state recurrent loop (top of GRU box)
    ax.annotate("", xy=(dyn_x + 2.7, 4.8), xytext=(dyn_x + 3.2, 4.8),
                arrowprops=dict(arrowstyle="->", color=c_teal_edge, lw=1.8, connectionstyle="arc3,rad=-1.2"))
    ax.text(dyn_x + 2.95, 5.2, "$h_{t-1}$", fontsize=8.2, fontweight="bold", color=c_teal_edge, ha="center")

    # Block 2 -> Block 3: Residual Head
    draw_arrow(dyn_x + 3.7, 3.85, dyn_x + 4.1, 3.85)
    draw_box(dyn_x + 4.1, 2.9, 1.3, 1.9, "#FFFFFF", c_teal_edge, "Residual Head", "$\\Delta z_t = \\text{MLP}(h_t)$\n$\\in \\mathbb{R}^{64}$")

    # Residual formulation summary at bottom of container
    ax.text(dyn_x + dyn_w/2, 1.8, "Residual Transition: $\\hat{z}_{t+1} = z_t + \\Delta z_t$", 
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#004D40")

    # Next Latent State \hat{z}_{t+1}
    draw_arrow(dyn_x + dyn_w, 3.85, 13.3, 3.85, color="#00695C", lw=2.2, label="$\\hat{z}_{t+1}$", label_pos="top")
    draw_box(13.3, 3.05, 1.2, 1.6, c_coral_fill, c_coral_edge, "$\\hat{z}_{t+1}$", "Imagined State\n$\\mathbb{R}^{64}$", title_color="#B71C1C")

    # Autoregressive Loop: Goes safely OVER the Transition Core
    # Path: from top of \hat{z}_{t+1} (x=13.9, y=4.65) up to y=6.4, across to x=5.8 (above z_t), down to top of z_t (y=5.1)
    ax.plot([13.9, 13.9], [4.65, 6.4], color="#C62828", linestyle="--", lw=2.0)
    ax.plot([13.9, 5.8], [6.4, 6.4], color="#C62828", linestyle="--", lw=2.0)
    draw_arrow(5.8, 6.4, 5.8, 5.1, color="#C62828", dashed=True, lw=2.0)
    
    ax.text(9.8, 6.65, "Autoregressive Open-Loop Rollout: $\\hat{z}_{t} \\leftarrow \\hat{z}_{t+1}$ ($H$ steps lookahead)", 
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#C62828")

    # ================= 4. STAGE 3: DUAL FORESIGHT HEADS & EDGE MPC =================
    # Top Branch: Visual Decoder D_psi
    ax.annotate("", xy=(15.1, 4.5), xytext=(14.5, 4.1),
                arrowprops=dict(arrowstyle="->", color="#1565C0", lw=2.0, connectionstyle="arc3,rad=-0.1"))
    draw_trapezoid(15.1, 3.3, 1.1, 1.4, 2.6, c_blue_fill, c_blue_edge, "Decoder $D_\\psi$")
    draw_arrow(16.2, 4.6, 16.8, 4.6)
    draw_box(16.8, 3.5, 1.4, 2.2, c_blue_fill, c_blue_edge, "$\\hat{o}_{t+1}$", "Imagined Frame\n$64\\times 64\\times 3$\n(Visual Telemetry)")

    # Bottom Branch: Grounded Collision Head C_xi
    ax.annotate("", xy=(15.1, 1.8), xytext=(14.5, 3.4),
                arrowprops=dict(arrowstyle="->", color="#EF6C00", lw=2.0, connectionstyle="arc3,rad=0.15"))
    draw_box(15.1, 0.9, 2.0, 1.6, c_amber_fill, c_amber_edge, "Collision Head ($C_\\xi$)", "MLP + Sigmoid\n$\\hat{c}_{t+1} \\in [0, 1]$\nPhysical Grounding", title_color="#D84315")

    # Edge Deployment Banner at bottom right
    callout = patches.FancyBboxPatch(
        (13.8, -0.55), 4.8, 1.15,
        boxstyle="round,pad=0.03,rounding_size=0.08",
        facecolor="#FFF8E1", edgecolor="#FFA000", linewidth=1.8, linestyle=":"
    )
    ax.add_patch(callout)
    ax.text(16.2, 0.25, "Real-Time Edge MPC Planning", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#E65100")
    ax.text(16.2, -0.12, "Evaluates 1,000+ candidate actions purely in $\\mathbb{R}^{64}$\n($<15$ ms on Jetson Orin Nano, zero pixel decoding during navigation!)", 
            ha="center", va="center", fontsize=7.6, color="#5D4037")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_pdf), exist_ok=True)
    plt.savefig(output_pdf, bbox_inches="tight")
    plt.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"Refined overhead loop system architecture diagram generated:\n  - {output_pdf}\n  - {output_png}")

if __name__ == "__main__":
    create_system_architecture_diagram()
