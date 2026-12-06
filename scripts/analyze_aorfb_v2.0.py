import json, math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.edgecolor": "#CBD5E1",
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

NAVY = "#0F2942"
TEAL = "#0D7377"
AMBER = "#B45309"
CRIMSON = "#B91C1C"
SLATE = "#475569"
LIGHT_BG = "#F8FAFC"
TEAL_BG = "#F0FDFA"

HA_TO_EV, HA_TO_KCAL = 27.211386245988, 627.509474

raw = json.loads(Path("intermediate/aorfb_paper4_results_v1_1.json").read_text())
tz = json.loads(Path("intermediate/aorfb_tzvpd_verified.json").read_text())
sp = raw["species"]
e_oh_b3 = sp["OH_minus"]["b3lyp_ha"]
e_oh_pbe = sp["OH_minus"]["pbe_ha"]

META = {
    "78_diO_5dLF":       ("5-Deazaflavin", None),
    "78_diO_LF":         ("Flavin (N10-Me)", None),
    "78_diO_Allox":      ("Alloxazine", None),
    "78_diNMe2_5dLF":    ("5-Deazaflavin", None),
    "23_diO_Phenazine":  ("Phenazine", None),
    "78_diOMe_5dLF":     ("5-Deazaflavin", None),
    "5_dLF":             ("5-Deazaflavin", None),
    "78_diNMe2_LF":      ("Flavin (N10-Me)", None),
    "78_diOMe_LF":       ("Flavin (N10-Me)", None),
    "LF_pH14":           ("Flavin (Exp.)", -0.620),
    "78_diNMe2_Allox":   ("Alloxazine", None),
    "78_diOMe_Allox":    ("Alloxazine", None),
    "DHPS":              ("Phenazine (Exp.)", -0.810),
    "ACA":               ("Alloxazine (Exp.)", -0.680),
    "78_diF_Allox":      ("Alloxazine (EWG)", None),
    "Alloxazine":        ("Alloxazine", None),
    "DHAQ":              ("Anthraq. (Exp.)", -0.680),
    "78_diCN_Allox":     ("Alloxazine (EWG)", None),
    "Phenazine":         ("Phenazine", None),
}

rows = []
for name, (fam, exp_e) in META.items():
    ox, red, oh = sp[f"{name}__ox"], sp[f"{name}__red"], sp[f"{name}__oh"]
    qox, qred = ox["charge"], red["charge"]
    dq2 = qred**2 - qox**2
    raw_b3 = -((red["b3lyp_ha"] - ox["b3lyp_ha"]) * HA_TO_EV) / 2.0
    raw_pbe = -((red["pbe_ha"] - ox["pbe_ha"]) * HA_TO_EV) / 2.0
    de_oh_b3 = (oh["b3lyp_ha"] - (ox["b3lyp_ha"] + e_oh_b3)) * HA_TO_KCAL
    de_oh_pbe = (oh["pbe_ha"] - (ox["pbe_ha"] + e_oh_pbe)) * HA_TO_KCAL
    rows.append({
        "anolyte": name, "family": fam, "qox": qox, "qred": qred, "dq2": dq2,
        "exp_E": exp_e, "raw_b3": raw_b3, "raw_pbe": raw_pbe,
        "dE_OH_b3": round(de_oh_b3, 2), "dE_OH_pbe": round(de_oh_pbe, 2),
        "omega": round(ox["parr_omega_eV"], 2)
    })

# Born fit on 4 anchors (SVP)
anchors = [r for r in rows if r["exp_E"] is not None]
x_a = np.array([r["dq2"] for r in anchors], dtype=float)
y_a = np.array([r["exp_E"] - r["raw_b3"] for r in anchors], dtype=float)
c1_svp, c0_svp = np.polyfit(x_a, y_a, 1)
c_naive_svp = float(np.mean(y_a))

# LOO-CV on 4 anchors (SVP)
loo_errs = []
for i in range(len(anchors)):
    xi = np.delete(x_a, i)
    yi = np.delete(y_a, i)
    m, b = np.polyfit(xi, yi, 1)
    pred = anchors[i]["raw_b3"] + b + m * anchors[i]["dq2"]
    loo_errs.append(abs(pred - anchors[i]["exp_E"]) * 1000.0)
mae_svp_loo = float(np.mean(loo_errs))

for r in rows:
    r["E_naive"] = round(r["raw_b3"] + c_naive_svp, 3)
    r["E_Born"] = round(r["raw_b3"] + c0_svp + c1_svp * r["dq2"], 3)
    r["OCV_Born"] = round(0.510 - r["E_Born"], 3)

mae_svp_naive = float(np.mean([abs(r["E_naive"] - r["exp_E"]) for r in anchors]) * 1000.0)
mae_svp_born = float(np.mean([abs(r["E_Born"] - r["exp_E"]) for r in anchors]) * 1000.0)

# Cross-functional PBE vs B3LYP across all 19 anolytes
r_e_pbe = float(np.corrcoef([r["raw_b3"] for r in rows], [r["raw_pbe"] for r in rows])[0, 1])
r_oh_pbe = float(np.corrcoef([r["dE_OH_b3"] for r in rows], [r["dE_OH_pbe"] for r in rows])[0, 1])

# Parr omega scaling across all 15 C4=O anolytes (Alloxazine + Flavin + 5-Deazaflavin)
c4o = [r for r in rows if any(k in r["family"] for k in ("Alloxazine", "Flavin", "5-Deazaflavin"))]
om_arr = np.array([r["omega"] for r in c4o])
oh_arr = np.array([r["dE_OH_b3"] for r in c4o])
slope_om, int_om = np.polyfit(om_arr, oh_arr, 1)
r_parr = float(np.corrcoef(om_arr, oh_arr)[0, 1])

rows.sort(key=lambda r: r["dE_OH_b3"], reverse=True)

verified = {
    "stats": {
        "n_anolytes_svp": len(rows),
        "n_species_svp": len(sp),
        "n_species_tzvpd": 24,
        "c0_svp": round(float(c0_svp), 4),
        "c1_svp": round(float(c1_svp), 4),
        "mae_svp_naive_mV": round(mae_svp_naive, 1),
        "mae_svp_born_mV": round(mae_svp_born, 1),
        "mae_svp_loo_mV": round(mae_svp_loo, 1),
        "mae_tz_naive_mV": round(tz["mae_naive_mV"], 1),
        "mae_tz_born_mV": round(tz["mae_born_mV"], 1),
        "c1_tz": round(tz["c1"], 4),
        "r_pbe_b3lyp_E": round(r_e_pbe, 4),
        "r_pbe_b3lyp_OH": round(r_oh_pbe, 4),
        "n_c4o": len(c4o),
        "r_parr": round(r_parr, 4),
        "r2_parr": round(r_parr**2, 4),
        "slope_parr": round(float(slope_om), 2),
        "intercept_parr": round(float(int_om), 2),
    },
    "svp_19": rows,
    "tzvpd_8": tz["species"],
}
Path("intermediate/aorfb_v1_1_verified_dataset.json").write_text(json.dumps(verified, indent=2))
print("Verified stats:", json.dumps(verified["stats"], indent=2))

# CSV export
csv_lines = ["anolyte,family,qox,qred,dq2,exp_E_V,E_naive_V,E_Born_V,OCV_Born_V,dE_OH_B3LYP_kcal,dE_OH_PBE_kcal,parr_omega_eV"]
for r in rows:
    exp_s = "" if r["exp_E"] is None else f"{r['exp_E']:.3f}"
    csv_lines.append(f"{r['anolyte']},{r['family']},{r['qox']},{r['qred']},{r['dq2']},{exp_s},{r['E_naive']:.3f},{r['E_Born']:.3f},{r['OCV_Born']:.3f},{r['dE_OH_b3']:.2f},{r['dE_OH_pbe']:.2f},{r['omega']:.2f}")
Path("intermediate/aorfb_v1_1_verified_dataset.csv").write_text("\n".join(csv_lines) + "\n")

# =========================================================================
# FIGURE 1: Conceptual Architecture (Isoalloxazine N5 -> 5-Deazaflavin C5)
# =========================================================================
fig, ax = plt.subplots(figsize=(10.5, 4.15), dpi=300)
fig.patch.set_facecolor("#FFFFFF")
ax.set_facecolor("#FFFFFF")
ax.set_xlim(0, 10.5)
ax.set_ylim(0, 4.15)
ax.axis("off")

def draw_tricyclic(ax, x0, y0, atom5="N5", atom5_color=CRIMSON, r78=r"$\mathrm{NMe_2}$",
                   ring_color=NAVY, highlight_c4=True):
    # Draw 3 fused horizontal hexagons (width dx=0.64 each)
    r = 0.36
    dx = r * math.sqrt(3)
    centers = [(x0, y0), (x0 + dx, y0), (x0 + 2*dx, y0)]
    angles = [90, 30, -30, -90, -150, 150]
    for idx, (cx, cy) in enumerate(centers):
        pts = [(cx + r*math.cos(math.radians(a)), cy + r*math.sin(math.radians(a))) for a in angles]
        for i in range(6):
            x1, y1 = pts[i]; x2, y2 = pts[(i+1)%6]
            ax.plot([x1, x2], [y1, y2], color=ring_color, lw=1.5)
        if idx == 0:
            # R7, R8 on left benzene ring (C7=150, C8=-150)
            for ang in [150, -150]:
                px = cx + r*math.cos(math.radians(ang))
                py = cy + r*math.sin(math.radians(ang))
                ex = px + 0.22*math.cos(math.radians(ang))
                ey = py + 0.22*math.sin(math.radians(ang))
                ax.plot([px, ex], [py, ey], color=ring_color, lw=1.3)
                ax.text(ex - 0.04, ey, r78, ha="right", va="center", fontsize=7.5, fontweight="bold", color=NAVY)
        elif idx == 1:
            # Top vertex = N5 or C5; Bottom vertex = N10-CH3
            tx, ty = pts[0]
            bx, by = pts[3]
            ax.scatter([tx], [ty], s=180, color="#FFFFFF", edgecolor=atom5_color, lw=1.6, zorder=5)
            ax.text(tx, ty, atom5, ha="center", va="center", fontsize=7.2, fontweight="bold", color=atom5_color, zorder=6)
            ax.plot([bx, bx], [by, by - 0.22], color=NAVY, lw=1.3)
            ax.text(bx, by - 0.32, r"$\mathrm{N10\text{-}CH_3}$", ha="center", va="top", fontsize=7.0, fontweight="bold", color=NAVY)
        elif idx == 2:
            # Right pyrimidinedione ring: C4=O at top (90 deg), C2=O at bottom-right (-30 deg), N3- at 30 deg
            tx, ty = pts[0]
            ax.plot([tx-0.03, tx-0.03], [ty, ty+0.22], color=CRIMSON if highlight_c4 else TEAL, lw=1.35)
            ax.plot([tx+0.03, tx+0.03], [ty, ty+0.22], color=CRIMSON if highlight_c4 else TEAL, lw=1.35)
            ax.text(tx, ty+0.30, "O (C4)", ha="center", va="bottom", fontsize=7.2, fontweight="bold",
                    color=CRIMSON if highlight_c4 else TEAL)
            rx, ry = pts[1]
            ax.text(rx+0.08, ry+0.04, r"$\mathrm{N3^-}$", ha="left", va="center", fontsize=6.8, color=SLATE)
            brx, bry = pts[2]
            ax.plot([brx, brx+0.18], [bry, bry-0.12], color=NAVY, lw=1.3)
            ax.text(brx+0.22, bry-0.14, "O", ha="left", va="top", fontsize=7.0, color=NAVY)

# Left Panel: N5 Isoalloxazine (Lumiflavin)
lb = FancyBboxPatch((0.15, 0.20), 4.82, 3.75, boxstyle="round,pad=0.06,rounding_size=0.14",
                    facecolor=LIGHT_BG, edgecolor="#CBD5E1", lw=1.1)
ax.add_patch(lb)
ax.text(2.56, 3.72, "(a) N5 Isoalloxazine / Flavin (Matched N10-Me Control)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=NAVY)
ax.text(2.56, 3.45, r"Electronegative N5 polarizes adjacent $\mathrm{C4=O}$ toward $\mathrm{OH^-}$ attack",
        ha="center", va="center", fontsize=7.5, color=SLATE)
draw_tricyclic(ax, 1.95, 2.25, atom5="N5", atom5_color=CRIMSON, r78=r"$\mathrm{R_{7,8}}$", highlight_c4=True)
ax.text(2.56, 1.05, r"Alkaline pH 14 trade-off ($\mathrm{7,8\text{-}diNMe_2\text{-}LF}$):",
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=CRIMSON)
ax.text(2.56, 0.76, r"• Higher electrophilicity ($\omega = 2.20\ \mathrm{eV}$); $\Delta E_{\mathrm{OH^-}} = -4.24$ (SVP) / $+23.98$ (TZVPD)",
        ha="center", va="center", fontsize=6.9, color=SLATE)
ax.text(2.56, 0.48, r"• Moderate cell voltage: $\mathrm{OCV}_{\mathrm{TZVPD}} = 1.199\ \mathrm{V}$ vs. $\mathrm{K_4[Fe(CN)_6]}$",
        ha="center", va="center", fontsize=6.9, color=SLATE)

# Center Arrow
arr = FancyArrowPatch((5.02, 2.10), (5.46, 2.10), arrowstyle="-|>,head_length=6,head_width=4",
                      color=TEAL, lw=2.3)
ax.add_patch(arr)
ax.text(5.24, 2.48, r"$\mathbf{N5 \rightarrow C5}$", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=TEAL)

# Right Panel: C5 5-Deazaflavin
rb = FancyBboxPatch((5.51, 0.20), 4.84, 3.75, boxstyle="round,pad=0.06,rounding_size=0.14",
                    facecolor=TEAL_BG, edgecolor=TEAL, lw=1.2)
ax.add_patch(rb)
ax.text(7.93, 3.72, "(b) Single-Atom Reprogrammed 5-Deazaflavin (C5)",
        ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEAL)
ax.text(7.93, 3.45, "Simultaneous C4=O hydrolysis shielding + higher cell voltage",
        ha="center", va="center", fontsize=7.5, color=SLATE)
draw_tricyclic(ax, 7.32, 2.25, atom5="C5", atom5_color=TEAL, r78=r"$\mathrm{R_{7,8}}$", highlight_c4=False)

box_r = FancyBboxPatch((5.72, 0.34), 4.42, 1.02, boxstyle="round,pad=0.05,rounding_size=0.1",
                       facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=1.0)
ax.add_patch(box_r)
ax.text(7.93, 1.16, r"True Pareto-Breaking Champion: $\mathrm{7,8\text{-}diNMe_2\text{-}5dLF}$ (TZVPD+D3BJ)",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY)
ax.text(7.93, 0.86, r"• $\Delta\Delta E_{\mathrm{OH^-}} = +2.25$ (TZVPD) / $+6.28$ (SVP) kcal/mol; $+8.91$ kcal/mol over ACA",
        ha="center", va="center", fontsize=6.8, color=TEAL)
ax.text(7.93, 0.56, r"• $\Delta E_{\mathrm{red}} = -78\ \mathrm{mV} \Rightarrow \mathrm{OCV} = 1.277\ \mathrm{V}$ (+61 mV safe margin above HER)",
        ha="center", va="center", fontsize=6.8, color=NAVY)

plt.tight_layout(pad=0.2)
fig.savefig("intermediate/aorfb_v1_1_fig1_n5_c5_concept.pdf", facecolor="#FFFFFF")

# =========================================================================
# FIGURE 2: Pareto Landscape & Parr Electrophilicity Law (19 Anolytes)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=300)
fig.patch.set_facecolor("#FFFFFF")

fam_colors = {
    "5-Deazaflavin": TEAL,
    "Flavin": "#0369A1",
    "Alloxazine": NAVY,
    "Phenazine": AMBER,
    "Anthraq": "#7C2D12",
}
for r in rows:
    ck = next(k for k in fam_colors if k in r["family"])
    marker = "*" if r["anolyte"] in ("78_diNMe2_5dLF", "78_diO_5dLF") else "o"
    sz = 135 if marker == "*" else 50
    ax1.scatter(r["OCV_Born"], r["dE_OH_b3"], s=sz, color=fam_colors[ck], marker=marker,
                edgecolor="white", lw=0.6, zorder=4)

# Draw pure N5 -> C5 arrows (same N10-Me scaffold)
r_map = {r["anolyte"]: r for r in rows}
for lf, dlf in [("LF_pH14", "5_dLF"), ("78_diOMe_LF", "78_diOMe_5dLF"), ("78_diNMe2_LF", "78_diNMe2_5dLF")]:
    ax1.annotate("", xy=(r_map[dlf]["OCV_Born"], r_map[dlf]["dE_OH_b3"]),
                 xytext=(r_map[lf]["OCV_Born"], r_map[lf]["dE_OH_b3"]),
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.3, alpha=0.85))

label_pts = [
    ("78_diNMe2_5dLF", (5, 5), TEAL, True),
    ("78_diO_5dLF", (6, -4), TEAL, True),
    ("5_dLF", (-42, 5), TEAL, False),
    ("LF_pH14", (-45, -10), "#0369A1", False),
    ("78_diNMe2_LF", (-68, -2), "#0369A1", False),
    ("ACA", (-28, -11), NAVY, False),
    ("DHPS", (6, -3), AMBER, False),
    ("DHAQ", (6, -8), "#7C2D12", False),
    ("78_diCN_Allox", (5, -4), NAVY, False),
]
for name, (ox, oy), col, bold in label_pts:
    ax1.annotate(name.replace("_", "-"), (r_map[name]["OCV_Born"], r_map[name]["dE_OH_b3"]),
                 xytext=(ox, oy), textcoords="offset points", fontsize=6.8,
                 fontweight="bold" if bold else "normal", color=col)

ax1.axvline(1.338, color=CRIMSON, ls="--", lw=1.1, label="pH 14 HER ceiling (1.338 V)")
ax1.axhline(0.0, color=SLATE, ls=":", lw=0.9, label=r"$\Delta E_{\mathrm{OH^-}} = 0$ threshold")
ax1.set_xlabel(r"Born-Corrected Cell OCV vs. $\mathrm{K_4[Fe(CN)_6]}$ (V, pH 14)", fontsize=8.2)
ax1.set_ylabel(r"Alkaline Hydrolysis Resistance $\Delta E_{\mathrm{OH^-}}$ (kcal/mol)", fontsize=8.2)
ax1.set_title("(a) Voltage–Hydrolysis Pareto & Pure N5→C5 Shifts", fontsize=9.0, fontweight="bold", color=NAVY)
ax1.grid(ls=":", alpha=0.45)
ax1.legend(fontsize=7.0, loc="lower left")

# Panel b: Parr Electrophilicity Law (15 C4=O anolytes)
for r in c4o:
    ck = next(k for k in fam_colors if k in r["family"])
    marker = "*" if r["anolyte"] in ("78_diNMe2_5dLF", "78_diO_5dLF") else "o"
    sz = 120 if marker == "*" else 48
    ax2.scatter(r["omega"], r["dE_OH_b3"], s=sz, color=fam_colors[ck], marker=marker,
                edgecolor="white", lw=0.6, zorder=4)

xs = np.linspace(0.55, 3.05, 50)
ax2.plot(xs, slope_om * xs + int_om, ls="--", color=AMBER, lw=1.3,
         label=f"OLS fit ($N={len(c4o)}$, $r={r_parr:.4f}$, $R^2={r_parr**2:.3f}$)")
for name, (ox, oy) in [("78_diO_5dLF", (6, -3)), ("78_diNMe2_5dLF", (6, 4)), ("5_dLF", (6, -2)),
                       ("LF_pH14", (5, 4)), ("ACA", (-24, -10)), ("78_diCN_Allox", (-52, 5))]:
    ax2.annotate(name.replace("_", "-"), (r_map[name]["omega"], r_map[name]["dE_OH_b3"]),
                 xytext=(ox, oy), textcoords="offset points", fontsize=6.8, color=NAVY)

ax2.set_xlabel(r"Global Parr Electrophilicity Index $\omega = \mu^2/(2\eta)$ (eV)", fontsize=8.2)
ax2.set_ylabel(r"Alkaline Hydrolysis Resistance $\Delta E_{\mathrm{OH^-}}$ (kcal/mol)", fontsize=8.2)
ax2.set_title(r"(b) Parr Electrophilicity Scaling at C4=O ($N=15$)", fontsize=9.0, fontweight="bold", color=NAVY)
ax2.grid(ls=":", alpha=0.45)
ax2.legend(fontsize=7.2, loc="upper right")

for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout(pad=0.8)
fig.savefig("intermediate/aorfb_v1_1_fig2_pareto_and_parr.pdf", facecolor="#FFFFFF")

# =========================================================================
# FIGURE 3: Pure N5->C5 Audit at def2-SVP vs def2-TZVPD+D3BJ & Born Calibration
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)
fig.patch.set_facecolor("#FFFFFF")

# Panel a: Pure N5->C5 shifts (dE_OH and dE_red) comparing SVP vs TZVPD+D3BJ
pairs = [
    ("Parent\n(LF→5dLF)", 6.36, 1.87, -93, -114),
    ("7,8-diOMe\n(LF→5dLF)", 5.70, None, -59, None),
    ("7,8-diNMe2\n(LF→5dLF)", 6.28, 2.25, -72, -78),
    ("7,8-diO\n(LF→5dLF)", 0.30, 0.36, +160, +71),
]
x = np.arange(len(pairs))
w = 0.34
svp_oh = [p[1] for p in pairs]
tz_oh  = [p[2] if p[2] is not None else 0 for p in pairs]

b1 = ax1.bar(x - w/2, svp_oh, width=w, color=NAVY, label="B3LYP/def2-SVP")
b2 = ax1.bar(x + w/2, tz_oh, width=w, color=TEAL, label="B3LYP-D3BJ/def2-TZVPD")
for i, p in enumerate(pairs):
    ax1.text(x[i] - w/2, p[1] + 0.18, f"+{p[1]:.2f}", ha="center", va="bottom", fontsize=7.0, color=NAVY)
    if p[2] is not None:
        ax1.text(x[i] + w/2, p[2] + 0.18, f"+{p[2]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)
    else:
        ax1.text(x[i] + w/2, 0.25, "SVP only", ha="center", va="bottom", fontsize=6.2, color=SLATE, rotation=90)
ax1.set_xticks(x)
ax1.set_xticklabels([p[0] for p in pairs], fontsize=7.5)
ax1.set_ylabel(r"Pure $\mathrm{N5 \to C5}$ Hydrolysis Gain $\Delta\Delta E_{\mathrm{OH^-}}$ (kcal/mol)", fontsize=8.0)
ax1.set_title(r"(a) Pure $\mathrm{N5 \to C5}$ Stabilization (Same N10-Me Core)", fontsize=8.8, fontweight="bold", color=NAVY)
ax1.set_ylim(0, 7.6)
ax1.grid(axis="y", ls=":", alpha=0.45)
ax1.legend(fontsize=7.2, loc="upper right")

# Panel b: Diffuse Triple-Zeta Born-Corrected Potential Ladder vs HER limit
tz_sp = tz["species"]
order = ["DHPS", "78_diNMe2_5dLF", "ACA", "5_dLF", "78_diNMe2_LF", "LF_pH14", "78_diO_LF", "78_diO_5dLF"]
vals = [tz_sp[k]["E_Born_V"] for k in order]
cols = [TEAL if "5dLF" in k else (AMBER if k == "DHPS" else NAVY) for k in order]
y_pos = np.arange(len(order))
ax2.barh(y_pos, vals, color=cols, height=0.62)
ax2.axvline(-0.828, color=CRIMSON, ls="--", lw=1.2, label="pH 14 HER limit (−0.828 V)")
for i, (k, v) in enumerate(zip(order, vals)):
    ocv = 0.510 - v
    ax2.text(v - 0.02, i, f"{v:+.3f} V (OCV {ocv:.2f} V)", ha="right", va="center",
             fontsize=6.8, color="#FFFFFF", fontweight="bold")
ax2.set_yticks(y_pos)
ax2.set_yticklabels([k.replace("_", "-") for k in order], fontsize=7.5)
ax2.set_xlim(-1.05, 0.0)
ax2.set_xlabel(r"Born-Corrected $E^\circ_{2e}$ vs. SHE (V, B3LYP-D3BJ/def2-TZVPD)", fontsize=8.0)
ax2.set_title("(b) TZVPD+D3BJ Redox Ladder (3-Anchor MAE = 25.5 mV)", fontsize=8.8, fontweight="bold", color=NAVY)
ax2.grid(axis="x", ls=":", alpha=0.45)
ax2.legend(fontsize=7.2, loc="lower left")

for ax in (ax1, ax2):
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

plt.tight_layout(pad=0.8)
fig.savefig("intermediate/aorfb_v1_1_fig3_tzvpd_and_pure_pairs.pdf", facecolor="#FFFFFF")
print("Generated all 3 vector PDFs for AORFB v1.1!")
