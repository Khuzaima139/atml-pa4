"""Task 3 analysis figures (PDF, 5.5 in text width or 2.7 in for a single side-by-side panel, fonts of at least
8 pt checked before saving, thinned ticks, tight bounding boxes). Every figure is drawn from the analysis tables."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

from task1.analysis_figures import FONT, HALF, RC, WIDTH, FigureError, _save, _thin, pdf_size_in  # noqa: E402,F401

DRAFTS = ("original", "off_policy_6304", "off_policy_6305", "on_policy_6304", "on_policy_6305")
RUNS = DRAFTS[1:]
DRAFT_STYLE = {"original": dict(color="black", marker="*", label="Original"),
               "off_policy_6304": dict(color="#1f5fa8", marker="o", label="Off-policy, seed 6304"),
               "off_policy_6305": dict(color="#7fa7d6", marker="s", label="Off-policy, seed 6305"),
               "on_policy_6304": dict(color="#b3401f", marker="^", label="On-policy, seed 6304"),
               "on_policy_6305": dict(color="#e39a6f", marker="v", label="On-policy, seed 6305")}
BANKS = ("teacher", "original_draft", "exact_spec_original_gamma4", "own_off_policy_6304", "own_off_policy_6305",
         "own_on_policy_6304", "own_on_policy_6305")
BANK_SHORT = {"teacher": "(i) target", "original_draft": "(ii) original", "exact_spec_original_gamma4": "(iii) spec.",
              "own_off_policy_6304": "own off 6304", "own_off_policy_6305": "own off 6305",
              "own_on_policy_6304": "own on 6304", "own_on_policy_6305": "own on 6305"}
PARTS = (("draft", "Draft proposal", "#1f5fa8"), ("verify", "Target verification", "#b3401f"),
         ("accept", "Acceptance and residual sampling", "#2a8a4a"), ("cache", "Cache rollback / advance", "#7b4aa8"))
GAMMA_FILL = {2: "full", 4: "none"}
SMOOTH = 10
FIGURE_FILES = ("T3_distill_loss.pdf", "T3_bank_alignment.pdf", "T3_round_time.pdf", "T3_speedup_vs_model.pdf",
                "T3_bank_vs_measured_acceptance.pdf")


def _f(v):
    return None if v in (None, "", "none") else float(v)


def fig_loss(T, out):
    rows = T["train_curve"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.2), layout="constrained")
        for r in RUNS:
            rr = [x for x in rows if x["run"] == r]
            xs = np.array([_f(x["cumulative_scored_tokens"]) for x in rr]) / 1000
            ys = np.array([_f(x["loss"]) for x in rr])
            st = DRAFT_STYLE[r]
            ax.plot(xs, ys, color=st["color"], linewidth=0.5, alpha=0.3)
            k = SMOOTH
            sm = np.convolve(ys, np.ones(k) / k, mode="valid")
            ax.plot(xs[k - 1:], sm, color=st["color"], linewidth=1.4, label=st["label"])
            sk = [i for i, x in enumerate(rr) if x["skipped"] in (True, "True")]
            if sk:
                ax.plot(xs[sk], ys[sk], linestyle="none", marker="x", color=st["color"], markersize=5)
        ax.set_xlabel("Cumulative teacher-scored tokens (thousands)")
        ax.set_ylabel("Forward KL per scored\ntoken (nats)")
        ax.set_ylim(bottom=0)
        _thin(ax)
        h, lab = ax.get_legend_handles_labels()
        h.append(Line2D([], [], color="gray", marker="x", linestyle="none"))
        lab.append("Skipped update")
        ax.set_title(f"Faint: per update (256 tokens); solid: mean of {SMOOTH} consecutive updates")
        ax.legend(h, lab, frameon=False, ncol=2)
        return _save(fig, out / "T3_distill_loss.pdf")


def _bank_cell(rows, bank, draft, metric, bn="1-64"):
    return _f(next(r[metric] for r in rows if r["bank"] == bank and r["draft"] == draft and r["group"] == "all"
                   and r["bin"] == bn))


def fig_bank(T, out):
    rows = T["bank_cells"]
    w = 0.16
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 3.6), layout="constrained", sharex=True)
        for ax, metric, ylab in ((axes[0], "one_minus_tv", "Expected acceptance\n1 - TV"),
                                 (axes[1], "forward_kl", "Forward KL (nats)")):
            vals = []
            for k, d in enumerate(DRAFTS):
                ys = [_bank_cell(rows, b, d, metric) for b in BANKS]
                vals += ys
                ax.bar(np.arange(len(BANKS)) + (k - 2) * w, ys, w, color=DRAFT_STYLE[d]["color"],
                       label=DRAFT_STYLE[d]["label"])
            lo, hi = min(vals), max(vals)
            ax.set_ylim(max(0.0, lo - 0.25 * (hi - lo)) if metric == "one_minus_tv" else 0, hi + 0.08 * (hi - lo))
            ax.set_ylabel(ylab)
            ax.yaxis.set_major_locator(MaxNLocator(4))
        axes[1].set_xticks(range(len(BANKS)), [BANK_SHORT[b] for b in BANKS], rotation=20)
        axes[1].set_xlabel("Prefix bank (positions 1-64, token-weighted over all prompts)")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, loc="outside lower center", ncol=3)
        return _save(fig, out / "T3_bank_alignment.pdf")


def fig_round_time(T, out):
    rows = {(r["draft"], int(r["gamma"])): r for r in T["spec_conditions"]}
    keys = [(d, g) for g in (2, 4) for d in DRAFTS]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.4), layout="constrained")
        bottom = np.zeros(len(keys))
        for part, label, color in PARTS:
            ys = np.array([_f(rows[k][f"per_round_{part}_ms"]) for k in keys])
            ax.bar(range(len(keys)), ys, 0.7, bottom=bottom, color=color, label=label)
            bottom += ys
        short = {"original": "orig.", "off_policy_6304": "off 6304", "off_policy_6305": "off 6305",
                 "on_policy_6304": "on 6304", "on_policy_6305": "on 6305"}
        ax.set_xticks(range(len(keys)), [f"{short[d]}\nγ={g}".replace(" ", "\n") for d, g in keys])
        ax.set_ylabel("Mean time per round (ms)")
        ax.yaxis.set_major_locator(MaxNLocator(5))
        fig.legend(frameon=False, loc="outside lower center", ncol=2)
        return _save(fig, out / "T3_round_time.pdf")


def fig_speedup(T, out):
    """Time ratio, throughput ratio and predicted S_hat per draft, one panel per gamma; the fixed-64 diagnostic
    (both runs return 64 tokens, so time ratio and throughput ratio coincide) is the length-matched reference."""
    rows = {(r["draft"], int(r["gamma"])): r for r in T["spec_conditions"]}
    fixed = {(r["draft"], int(r["gamma"])): r for r in T["fixed64"]}
    short = {"original": "orig.", "off_policy_6304": "off\n6304", "off_policy_6305": "off\n6305",
             "on_policy_6304": "on\n6304", "on_policy_6305": "on\n6305"}
    marks = (("time", "Time ratio (95% CI)", "o", "#1f5fa8", -0.27), ("thr", "Throughput ratio (95% CI)", "s", "#b3401f", -0.09),
             ("fix", "Fixed-64 ratio (95% CI)", "D", "#2a8a4a", 0.09))
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained", sharey=True)
        lows, highs = [], []
        for ax, g in zip(axes, (2, 4)):
            for k, d in enumerate(DRAFTS):
                r, f = rows[(d, g)], fixed[(d, g)]
                vals = {"time": (_f(r["S_measured"]), _f(r["S_ci_low"]), _f(r["S_ci_high"])),
                        "thr": (_f(r["throughput_ratio"]), _f(r["throughput_ratio_ci_low"]),
                                _f(r["throughput_ratio_ci_high"])),
                        "fix": (_f(f["S_measured"]), _f(f["S_ci_low"]), _f(f["S_ci_high"]))}
                for key, _, mk, col, off in marks:
                    y, lo, hi = vals[key]
                    ax.errorbar([k + off], [y], yerr=[[y - lo], [hi - y]], color=col, marker=mk, markersize=4,
                                linestyle="none", elinewidth=0.8, capsize=1.5)
                    lows.append(lo)
                    highs.append(hi)
                sh = _f(r["S_hat"])
                ax.plot([k + 0.2, k + 0.34], [sh, sh], color="black", linewidth=2.0)
                lows.append(sh)
                highs.append(sh)
            ax.axhline(1.0, color="gray", linewidth=0.6)
            ax.set_xticks(range(len(DRAFTS)), [short[d] for d in DRAFTS])
            ax.set_xlim(-0.5, len(DRAFTS) - 0.5)
            ax.set_title(f"γ = {g}")
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
        axes[0].set_ylabel("Speedup over target-only")
        pad = 0.03
        axes[0].set_ylim(min(lows) - pad, max(highs) + pad)
        h = [Line2D([], [], color=c, marker=m, linestyle="none", markersize=4, label=lab) for _, lab, m, c, _ in marks]
        h.append(Line2D([], [], color="black", linewidth=2.0, label="Predicted Ŝ"))
        fig.legend(handles=h, frameon=False, loc="outside lower center", ncol=2)
        return _save(fig, out / "T3_speedup_vs_model.pdf")


def fig_bank_vs_measured(T, out):
    bank = T["bank_cells"]
    spec = T["spec_conditions"]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(HALF, 2.7), layout="constrained")
        vals = []
        for r in spec:
            d, g = r["draft"], int(r["gamma"])
            st = DRAFT_STYLE[d]
            x = _bank_cell(bank, "teacher", d, "one_minus_tv")
            y = _f(r["accepted_per_examined"])
            lo, hi = _f(r["accepted_per_examined_ci_low"]), _f(r["accepted_per_examined_ci_high"])
            ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], color=st["color"], marker=st["marker"],
                        markerfacecolor=st["color"] if g == 2 else "white", linestyle="none", elinewidth=0.8,
                        capsize=2)
            vals += [x, lo, hi]
        lo, hi = min(vals) - 0.005, max(vals) + 0.005
        ax.plot([lo, hi], [lo, hi], color="gray", linewidth=0.8, linestyle="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_xlabel("Bank (i) expected acceptance\n1 - TV, positions 1-64")
        ax.set_ylabel("Measured accepted / examined\n(95% CI)")
        ax.xaxis.set_major_locator(MultipleLocator(0.01))
        ax.yaxis.set_major_locator(MultipleLocator(0.01))
        h = [Line2D([], [], color=DRAFT_STYLE[d]["color"], marker=DRAFT_STYLE[d]["marker"], linestyle="none",
                    label=DRAFT_STYLE[d]["label"].replace(", seed ", " ")) for d in DRAFTS]
        h += [Line2D([], [], color="gray", marker="o", linestyle="none", markerfacecolor="gray", label="γ = 2"),
              Line2D([], [], color="gray", marker="o", linestyle="none", markerfacecolor="white", label="γ = 4")]
        fig.legend(handles=h, frameon=False, loc="outside lower center", ncol=2)
        return _save(fig, out / "T3_bank_vs_measured_acceptance.pdf")


def make_all(T, out, info=None):
    names = [fig_loss(T, out), fig_bank(T, out), fig_round_time(T, out), fig_speedup(T, out),
             fig_bank_vs_measured(T, out)]
    if tuple(names) != FIGURE_FILES:
        raise FigureError(f"figure names {names}")
    if info is not None:
        info["size_inches"] = {n: [round(v, 3) for v in pdf_size_in(out / n)] for n in names}
    return names
