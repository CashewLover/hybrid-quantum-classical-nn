import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from hybrid_qml.figures import CLASS_STYLE, VARIANT_STYLE
from hybrid_qml.protocol import PARITY_VARIANTS, MOONS_VARIANTS, ProtocolConfig
from hybrid_qml.report import load_run_folder
from hybrid_qml.statistics import compute_sensitivity, evaluate_hypotheses, summarize_variants

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7.6,
        "axes.titlesize": 8.4,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 6.9,
        "ytick.labelsize": 6.9,
        "legend.fontsize": 6.3,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "lines.linewidth": 1.25,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)

RUN_DIR = ROOT / "reference_run"
OUT_DIR = ROOT / "paper" / "figures"
MARGIN = 0.02
CEILING = 0.75


def clean_axes(ax):
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.45, color="#CCCCCC")
    ax.set_axisbelow(True)


def load_inputs():
    manifest, records = load_run_folder(RUN_DIR)
    proto_dict = dict(manifest["run_spec"]["protocol"])
    proto_dict["frame_epochs"] = tuple(proto_dict["frame_epochs"])
    proto_dict["negative_control_seeds"] = tuple(proto_dict["negative_control_seeds"])
    cfg = ProtocolConfig(**proto_dict)
    summaries = summarize_variants(records, cfg)
    hypotheses, _ = evaluate_hypotheses(
        records, preset=str(manifest["run_spec"]["preset"]), cfg=cfg
    )
    sensitivity = compute_sensitivity(records, cfg)
    return manifest, records, summaries, hypotheses, sensitivity


def save_pdf(fig, name):
    out = OUT_DIR / name
    fig.savefig(out, format="pdf", dpi=300)
    plt.close(fig)
    return out


def draw_circuit(manifest):
    proto = manifest["run_spec"]["protocol"]
    n = int(proto["n_qubits_moons"])
    layers = int(proto["n_layers"])
    n_parity = int(proto["n_qubits_parity"])

    fig = plt.figure(figsize=(6.26, 2.15))
    ax = fig.add_axes([0, 0, 1, 1])
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")

    ink = "#2B2B2B"
    muted = "#6B7280"
    box_edge = "#4B5563"
    panel_edge = "#9CA3AF"
    panel_fill = "#FAFAFA"

    x_start, x_end = 0.24, 8.06
    ys = [n - 1 - q for q in range(n)]
    top, bottom = float(ys[0]), float(ys[-1])

    for q, y in enumerate(ys):
        ax.plot([x_start, x_end], [y, y], color=ink, linewidth=0.85, zorder=1)
        ax.text(
            x_start - 0.15,
            y,
            rf"$q_{q}\,|0\rangle$",
            ha="right",
            va="center",
            fontsize=7.4,
            color=ink,
        )

    def box(cx, cy, w, h, text, fontsize=7.0):
        ax.add_patch(
            patches.Rectangle(
                (cx - w / 2, cy - h / 2),
                w,
                h,
                facecolor="white",
                edgecolor=box_edge,
                linewidth=0.75,
                zorder=3,
            )
        )
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize, color=ink, zorder=4)

    block_left, block_right = 0.58, 5.43
    block_bottom, block_top = bottom - 0.55, top + 0.55
    ax.add_patch(
        patches.Rectangle(
            (block_left, block_bottom),
            block_right - block_left,
            block_top - block_bottom,
            facecolor=panel_fill,
            edgecolor=panel_edge,
            linestyle=(0, (4, 3)),
            linewidth=0.7,
            zorder=0,
        )
    )
    ax.text(
        block_left + 0.02,
        block_top + 0.10,
        rf"Repeated block ($\ell=1,\ldots,L$)",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color=ink,
    )
    ax.text(
        block_right,
        block_top + 0.10,
        rf"shown: $n={n}$; parity: $n={n_parity}$",
        ha="right",
        va="bottom",
        fontsize=6.6,
        color=muted,
    )

    enc_cx, rot_cx = 1.19, 2.46
    for q, y in enumerate(ys):
        box(enc_cx, y, 0.86, 0.42, rf"$R_Y(s\,x_{q})$", fontsize=6.9)
    for q, y in enumerate(ys):
        box(rot_cx, y, 1.16, 0.42, r"$\mathrm{Rot}(\phi,\theta,\omega)$", fontsize=6.9)

    ring_x = [3.66 + 0.38 * q for q in range(n)]
    for q in range(n):
        cx = ring_x[q]
        cy, ty = ys[q], ys[(q + 1) % n]
        ax.plot([cx, cx], [cy, ty], color=ink, linewidth=0.85, zorder=2)
        ax.scatter([cx], [cy], s=10, color=ink, zorder=4)
        ax.scatter(
            [cx],
            [ty],
            s=75,
            facecolors="white",
            edgecolors=ink,
            linewidths=0.75,
            zorder=4,
        )
        ax.scatter([cx], [ty], s=32, marker="+", color=ink, linewidths=0.7, zorder=5)

    ring_left, ring_right = ring_x[0] - 0.16, ring_x[-1] + 0.16
    bracket_y = block_bottom - 0.17
    ax.plot(
        [ring_left, ring_left, ring_right, ring_right],
        [bracket_y + 0.09, bracket_y, bracket_y, bracket_y + 0.09],
        color=muted,
        linewidth=0.7,
    )
    ax.text(
        (ring_left + ring_right) / 2,
        bracket_y - 0.06,
        "Entanglement switch: CNOT ring or I",
        ha="center",
        va="top",
        fontsize=6.4,
        color=muted,
    )

    ax.text(
        5.86,
        (top + bottom) / 2,
        rf"$\times\, L={layers}$",
        ha="center",
        va="center",
        fontsize=8.2,
        color=ink,
    )

    meas_cx = 6.78
    for q, y in enumerate(ys):
        box(meas_cx, y, 1.04, 0.42, rf"$\langle Z_{q}\rangle$", fontsize=7.2)

    ax.set_xlim(-0.56, 8.30)
    ax.set_ylim(block_bottom - 0.62, block_top + 0.40)
    return save_pdf(fig, "fig1_circuit.pdf")


def draw_moons_paired(records, summaries, hypotheses):
    by_var_seed = {}
    for rec in records:
        if rec["experiment"] == "e2_moons":
            by_var_seed.setdefault(rec["variant"], {})[int(rec["seed"])] = float(
                rec["final_metrics"]["final_test_acc"]
            )
    sum_map = {(s.experiment, s.variant): s for s in summaries}
    seeds = sorted(by_var_seed["hybrid_entangled"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.26, 2.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)

    clean_axes(ax1)
    x_pos = np.arange(len(MOONS_VARIANTS), dtype=float)
    for s in seeds:
        ys = [by_var_seed[v][s] for v in MOONS_VARIANTS]
        ax1.plot(x_pos, ys, color="#94A3B8", linewidth=0.55, alpha=0.42, zorder=1)

    rng = np.random.default_rng(42)
    for idx, var in enumerate(MOONS_VARIANTS):
        st = VARIANT_STYLE[var]
        vals = np.array([by_var_seed[var][s] for s in seeds])
        jitter = rng.uniform(-0.07, 0.07, size=vals.size)
        ax1.scatter(
            np.full_like(vals, idx) + jitter - 0.08,
            vals,
            color=st["color"],
            marker=st["marker"],
            s=12,
            alpha=0.62,
            linewidths=0.0,
            zorder=2,
        )
        sm = sum_map[("e2_moons", var)]
        yerr = [[sm.test_acc_mean - sm.test_acc_ci_low], [sm.test_acc_ci_high - sm.test_acc_mean]]
        ax1.errorbar(
            [idx + 0.16],
            [sm.test_acc_mean],
            yerr=yerr,
            fmt=st["marker"],
            color="#111111",
            markerfacecolor=st["color"],
            markersize=4.6,
            capsize=2.2,
            linewidth=1.15,
            zorder=4,
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(
        ["Hybrid\n(entangled)", "Hybrid\n(no ent.)", "Classical\nMLP", "No middle\nblock"],
        fontsize=6.8,
    )
    ax1.set_ylabel("Final-epoch test accuracy")
    ax1.set_title(f"(a) Paired test accuracy (N = {len(seeds)} seeds)")
    ax1.set_xlim(-0.45, len(MOONS_VARIANTS) - 0.55)

    clean_axes(ax2)
    ax2.axhspan(-MARGIN, MARGIN, color="#E2E8F0", alpha=0.7, zorder=0)
    ax2.axhline(0.0, color="#334155", linestyle="--", linewidth=0.85, zorder=1)
    ax2.axhline(-MARGIN, color="#64748B", linestyle=":", linewidth=0.8, zorder=1)
    ax2.axhline(MARGIN, color="#64748B", linestyle=":", linewidth=0.8, zorder=1)
    ax2.text(-0.43, 0.010, "±0.02\nzone", fontsize=5.9, color="#475569", ha="left", va="bottom")

    h_moons = [h for h in hypotheses if h.hypothesis_id in {"H1", "H2"}]
    for idx, h in enumerate(h_moons):
        diffs = np.array([by_var_seed[h.variant_a][s] - by_var_seed[h.variant_b][s] for s in seeds])
        jitter = rng.uniform(-0.06, 0.06, size=diffs.size)
        col = "#0072B2" if h.hypothesis_id == "H1" else "#D55E00"
        mk = "o" if h.hypothesis_id == "H1" else "s"
        ax2.scatter(
            np.full_like(diffs, idx) + jitter - 0.10,
            diffs,
            color=col,
            marker=mk,
            s=13,
            alpha=0.62,
            linewidths=0.0,
            zorder=2,
        )
        yerr = [[h.mean_diff - h.ci_low], [h.ci_high - h.mean_diff]]
        ax2.errorbar(
            [idx + 0.15],
            [h.mean_diff],
            yerr=yerr,
            fmt=mk,
            color="#111111",
            markerfacecolor=col,
            markersize=4.8,
            capsize=2.6,
            linewidth=1.2,
            zorder=4,
        )

    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["H1: Hybrid −\nClassical MLP", "H2: Entangled −\nno entanglement"], fontsize=6.8)
    ax2.set_ylabel("Paired accuracy difference (A − B)")
    ax2.set_title("(b) Paired differences and 95% CIs")
    ax2.set_xlim(-0.48, 1.48)
    return save_pdf(fig, "fig2_moons_paired.pdf")


def draw_moons_boundaries(records, raw_dir):
    data = dict(np.load(raw_dir / "e2_moons__seed000_data.npz"))
    frames = {v: dict(np.load(raw_dir / f"e2_moons__{v}__seed000_frames.npz")) for v in MOONS_VARIANTS}
    fig, axes = plt.subplots(2, 2, figsize=(6.26, 5.15), layout="constrained", sharex=True, sharey=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.06)
    fig.patch.set_facecolor("white")
    x_tr, y_tr = data["X_train"], data["y_train"]
    im_ref = None
    tags = ["(a)", "(b)", "(c)", "(d)"]
    for idx, (ax, var) in enumerate(zip(axes.flat, MOONS_VARIANTS)):
        fr = frames[var]
        rec = next(
            r for r in records if r["experiment"] == "e2_moons" and r["variant"] == var and int(r["seed"]) == 0
        )
        ep = int(rec["epochs"])
        acc = float(rec["final_metrics"]["final_test_acc"])
        gx, gy = fr["grid_x"], fr["grid_y"]
        probs = fr[f"frame_{ep}"]
        ax.set_facecolor("white")
        im_ref = ax.imshow(
            probs,
            origin="lower",
            extent=[float(gx.min()), float(gx.max()), float(gy.min()), float(gy.max())],
            aspect="auto",
            cmap="RdBu_r",
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
            alpha=0.82,
        )
        xx, yy = np.meshgrid(gx, gy)
        ax.contour(xx, yy, probs, levels=[0.5], colors=["#111111"], linewidths=1.0)
        for cls_val in (0, 1):
            mask = y_tr == cls_val
            st = CLASS_STYLE[cls_val]
            ax.scatter(
                x_tr[mask, 0],
                x_tr[mask, 1],
                c=st["color"],
                marker=st["marker"],
                s=12,
                edgecolors="white",
                linewidths=0.35,
                alpha=0.95,
                label=st["label"],
            )
        ax.set_title(f"{tags[idx]} {VARIANT_STYLE[var]['short'].replace(chr(10), ' ')}\nseed 0, test acc = {acc:.3f}", fontsize=7.5)
        if idx % 2 == 0:
            ax.set_ylabel("Standardized feature $x_2$", fontsize=7.4)
        if idx >= 2:
            ax.set_xlabel("Standardized feature $x_1$", fontsize=7.4)
        ax.tick_params(labelsize=6.5, length=2.2, width=0.5)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=6.0, frameon=True, facecolor="white", framealpha=0.9,
                      borderpad=0.25, handletextpad=0.35, labelspacing=0.2)
    cbar = fig.colorbar(im_ref, ax=axes.ravel().tolist(), shrink=0.88, aspect=22, pad=0.015)
    cbar.set_label("Predicted P(class = 1)", fontsize=7.2)
    cbar.ax.tick_params(labelsize=6.4, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
    return save_pdf(fig, "fig3_moons_boundaries.pdf")


def plot_curve_group(ax, records, experiment, variants, title):
    clean_axes(ax)
    for var in variants:
        curves = [
            rec["history"]["test_acc"]
            for rec in records
            if rec["experiment"] == experiment and rec["variant"] == var
        ]
        arr = np.asarray(curves, dtype=float)
        epochs = np.arange(1, arr.shape[1] + 1)
        mean = arr.mean(axis=0)
        sd = arr.std(axis=0, ddof=1)
        st = VARIANT_STYLE[var]
        ax.plot(
            epochs,
            mean,
            color=st["color"],
            linestyle=st["linestyle"],
            linewidth=1.25,
            label=st["short"].replace("\n", " "),
        )
        ax.fill_between(epochs, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=st["color"], alpha=0.14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (mean ± 1 SD)")
    ax.set_title(title)


def draw_parity(records, summaries):
    by_var_seed = {}
    for rec in records:
        if rec["experiment"] == "e3_parity":
            by_var_seed.setdefault(rec["variant"], {})[int(rec["seed"])] = float(
                rec["final_metrics"]["final_test_acc"]
            )
    sum_map = {(s.experiment, s.variant): s for s in summaries}
    seeds = sorted(by_var_seed["parity_entangled"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.26, 2.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)

    clean_axes(ax1)
    x_pos = np.arange(len(PARITY_VARIANTS), dtype=float)
    chance = ax1.axhline(0.5, color="#475569", linestyle="--", linewidth=0.9, label="Chance (0.50)", zorder=1)
    ceil = ax1.axhline(CEILING, color="#991B1B", linestyle=":", linewidth=0.9, label="Additive ceiling (0.75)", zorder=1)

    for s in seeds:
        ys = [by_var_seed[v][s] for v in PARITY_VARIANTS]
        ax1.plot(x_pos, ys, color="#94A3B8", linewidth=0.55, alpha=0.42, zorder=1)

    rng = np.random.default_rng(99)
    for idx, var in enumerate(PARITY_VARIANTS):
        st = VARIANT_STYLE[var]
        vals = np.array([by_var_seed[var][s] for s in seeds])
        jitter = rng.uniform(-0.06, 0.06, size=vals.size)
        ax1.scatter(
            np.full_like(vals, idx) + jitter - 0.08,
            vals,
            color=st["color"],
            marker=st["marker"],
            s=13,
            alpha=0.65,
            linewidths=0.0,
            zorder=2,
        )
        sm = sum_map[("e3_parity", var)]
        yerr = [[sm.test_acc_mean - sm.test_acc_ci_low], [sm.test_acc_ci_high - sm.test_acc_mean]]
        ax1.errorbar(
            [idx + 0.15],
            [sm.test_acc_mean],
            yerr=yerr,
            fmt=st["marker"],
            color="#111111",
            markerfacecolor=st["color"],
            markersize=4.6,
            capsize=2.2,
            linewidth=1.15,
            zorder=4,
        )

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["Parity\n(entangled)", "Parity\n(ent.-off)", "Classical\nMLP (ref.)"], fontsize=6.8)
    ax1.set_ylim(0.36, 1.045)
    ax1.set_ylabel("Final-epoch test accuracy")
    ax1.set_title(f"(a) Parity test accuracy (N = {len(seeds)} seeds)")
    ax1.legend(
        handles=[chance, ceil],
        loc="lower right",
        fontsize=6.0,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        borderpad=0.25,
        handlelength=1.6,
        handletextpad=0.4,
    )

    plot_curve_group(
        ax2,
        records,
        "e3_parity",
        list(PARITY_VARIANTS),
        f"(b) Parity learning curves (N = {len(seeds)} seeds)",
    )
    ax2.axhline(0.5, color="#475569", linestyle="--", linewidth=0.9, label="Chance (0.50)", zorder=1)
    ax2.set_ylim(0.36, 1.045)
    ax2.legend(
        loc="center right",
        fontsize=6.0,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        borderpad=0.25,
        handlelength=1.6,
        handletextpad=0.4,
        labelspacing=0.25,
    )
    return save_pdf(fig, "fig4_parity_accuracy_curves.pdf")


def draw_parity_boundaries(records, raw_dir):
    data = dict(np.load(raw_dir / "e3_parity__seed000_data.npz"))
    frames = {v: dict(np.load(raw_dir / f"e3_parity__{v}__seed000_frames.npz")) for v in PARITY_VARIANTS}
    fig, axes = plt.subplots(1, 3, figsize=(6.26, 2.52), layout="constrained", sharex=True, sharey=True)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04)
    fig.patch.set_facecolor("white")
    x_tr, y_tr = data["X_train"], data["y_train"]
    im_ref = None
    tags = ["(a)", "(b)", "(c)"]
    short_titles = ["(a) Parity (entangled)", "(b) Parity (entanglement-off)", "(c) Classical MLP (ref.)"]
    for idx, (ax, var) in enumerate(zip(axes, PARITY_VARIANTS)):
        fr = frames[var]
        rec = next(
            r for r in records if r["experiment"] == "e3_parity" and r["variant"] == var and int(r["seed"]) == 0
        )
        ep = int(rec["epochs"])
        acc = float(rec["final_metrics"]["final_test_acc"])
        gx, gy = fr["grid_x"], fr["grid_y"]
        probs = fr[f"frame_{ep}"]
        ax.set_facecolor("white")
        im_ref = ax.imshow(
            probs,
            origin="lower",
            extent=[float(gx.min()), float(gx.max()), float(gy.min()), float(gy.max())],
            aspect="auto",
            cmap="RdBu_r",
            vmin=0.0,
            vmax=1.0,
            interpolation="bilinear",
            alpha=0.82,
        )
        xx, yy = np.meshgrid(gx, gy)
        ax.contour(xx, yy, probs, levels=[0.5], colors=["#111111"], linewidths=1.0)
        for cls_val in (0, 1):
            mask = y_tr == cls_val
            st = CLASS_STYLE[cls_val]
            ax.scatter(
                x_tr[mask, 0],
                x_tr[mask, 1],
                c=st["color"],
                marker=st["marker"],
                s=10,
                edgecolors="white",
                linewidths=0.3,
                alpha=0.95,
                label=st["label"],
            )
        ax.set_title(f"{short_titles[idx]}\nseed 0, test acc = {acc:.3f}", fontsize=7.0)
        if idx == 0:
            ax.set_ylabel("Standardized feature $x_2$", fontsize=7.3)
            ax.legend(loc="center", fontsize=5.8, frameon=True, facecolor="white", framealpha=0.9,
                      borderpad=0.22, handletextpad=0.3, labelspacing=0.18)
        ax.set_xlabel("Standardized feature $x_1$", fontsize=7.3)
        ax.tick_params(labelsize=6.4, length=2.1, width=0.5)
    cbar = fig.colorbar(im_ref, ax=axes.tolist(), shrink=0.88, aspect=22, pad=0.015)
    cbar.set_label("Predicted P(class = 1)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.3, length=2, width=0.5)
    cbar.outline.set_linewidth(0.5)
    return save_pdf(fig, "fig5_parity_boundaries.pdf")


def draw_sensitivity(sensitivity, hypotheses):
    fig, axes = plt.subplots(1, 3, figsize=(6.26, 2.72), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.05)
    colors = {"H1": "#0072B2", "H2": "#D55E00", "H3": "#009E73"}
    titles = {
        "H1": "H1: Hybrid (entangled)\n− Classical MLP",
        "H2": "H2: Hybrid (entangled)\n− Hybrid (off)",
        "H3": "H3: Parity (entangled)\n− Parity (off)",
    }
    legend_handles = []
    for ax, h in zip(axes, hypotheses):
        clean_axes(ax)
        rows = sorted(
            (r for r in sensitivity if r["hypothesis_id"] == h.hypothesis_id),
            key=lambda r: int(r["epoch"]),
        )
        epochs = np.array([int(r["epoch"]) for r in rows], dtype=float)
        means = np.array([float(r["mean_diff"]) for r in rows], dtype=float)
        medians = np.array([float(r["median_diff"]) for r in rows], dtype=float)
        lows = np.array([float(r["ci_low"]) for r in rows], dtype=float)
        highs = np.array([float(r["ci_high"]) for r in rows], dtype=float)
        color = colors[h.hypothesis_id]

        ax.axhline(0.0, color="#334155", linestyle="--", linewidth=0.8, zorder=1)
        band = None
        if h.hypothesis_id in {"H1", "H2"}:
            band = ax.axhspan(-MARGIN, MARGIN, color="#E2E8F0", alpha=0.72, zorder=0)
            ax.axhline(-MARGIN, color="#64748B", linestyle=":", linewidth=0.75, zorder=1)
            ax.axhline(MARGIN, color="#64748B", linestyle=":", linewidth=0.75, zorder=1)
        mean_artist = ax.errorbar(
            epochs,
            means,
            yerr=[means - lows, highs - means],
            color=color,
            marker="o",
            markersize=3.2,
            capsize=2.0,
            linewidth=1.25,
            zorder=3,
        )[0]
        (median_artist,) = ax.plot(
            epochs,
            medians,
            color=color,
            linestyle=":",
            marker="s",
            markersize=2.5,
            linewidth=1.0,
            alpha=0.9,
            zorder=2,
        )
        ax.set_title(titles[h.hypothesis_id], fontsize=7.2, pad=3)
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs.astype(int))
        if h.hypothesis_id == "H3":
            ax.set_ylim(-0.02, 0.54)
            ax.set_yticks([0.0, 0.2, 0.4])
        else:
            ax.set_ylim(-0.032, 0.088 if h.hypothesis_id == "H1" else 0.028)
        if h.hypothesis_id == "H1":
            ax.set_ylabel("Paired accuracy difference (A − B)")
        if h.hypothesis_id == "H1":
            legend_handles = [
                (mean_artist, "Mean (95% CI)"),
                (median_artist, "Median"),
                (band, "Equivalence zone (±0.02)"),
            ]

    fig.legend(
        [h for h, _ in legend_handles],
        [t for _, t in legend_handles],
        loc="outside lower center",
        ncol=3,
        fontsize=6.2,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.2,
    )
    return save_pdf(fig, "fig6_sensitivity.pdf")


def main():
    manifest, records, summaries, hypotheses, sensitivity = load_inputs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = [
        draw_circuit(manifest),
        draw_moons_paired(records, summaries, hypotheses),
        draw_moons_boundaries(records, RUN_DIR / "raw"),
        draw_parity(records, summaries),
        draw_parity_boundaries(records, RUN_DIR / "raw"),
        draw_sensitivity(sensitivity, hypotheses),
    ]
    for p in paths:
        print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
