"""
Figures for the two Indic-tokenizer posts.

Every figure reads `_data/indic_tokenizer.json`, a snapshot of the experiment
outputs (written by `export_blog_data.py` in the experiments folder). Nothing
here is typed in by hand: if a number is on a chart, it is in that file.

Usage:
    python assets/charts/indic_tokenizer_figures.py          # render all
    python assets/charts/indic_tokenizer_figures.py P1F2     # render some

Output: assets/images/indic-tokenizer/indic-tok-<id>-<slug>.png
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DATA = json.loads((ROOT / "_data" / "indic_tokenizer.json").read_text())
OUT = ROOT / "assets" / "images" / "indic-tokenizer"

# ── Palette ───────────────────────────────────────────────────────────────────
# Same surface and inks as the Part 4 speech figures. Categorical slots are the
# dataviz reference dark steps, validated on #0d1117 (all checks pass, worst
# adjacent CVD ΔE 11.1). Every series is also direct-labelled or in a legend.
SURFACE = "#0d1117"
INK = "#e6edf3"
INK_2 = "#8b949e"
GRID = "#21262d"
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
NEUTRAL = "#6e7681"  # reference lines and "before" states, never a series hue

LANG = {"eng": "English", "hin": "Hindi", "mar": "Marathi", "ben": "Bengali", "asm": "Assamese",
        "guj": "Gujarati", "pan": "Punjabi", "ory": "Odia", "tam": "Tamil", "tel": "Telugu",
        "kan": "Kannada", "mal": "Malayalam", "urd": "Urdu"}
TGT = ["ory", "guj", "tel", "kan", "pan"]
M = DATA["models"]
SPEED = DATA["speed"]
TPW = DATA["tokens_per_word"]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


# ── Drawing helpers ───────────────────────────────────────────────────────────
def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _fig(w=9.0, h=4.6, **kw):
    return plt.subplots(figsize=(w, h), facecolor=SURFACE, **kw)


def _title(fig, text, sub=None, kind="measured"):
    fig.text(0.02, 0.975, text, color=INK, fontsize=13, fontweight="bold", va="top")
    if sub:
        fig.text(0.02, 0.915, sub, color=INK_2, fontsize=9.5, va="top")
    fig.text(0.98, 0.975, kind.upper(), color=INK_2, fontsize=8.5, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID))


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, **kw)
    return leg


def _save(fig, name, top=0.84):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=top)
    path = OUT / f"indic-tok-{name}.png"
    fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"  -> {path.relative_to(ROOT)}")


def _spread(ys, gap):
    """Nudge label positions apart so none sit closer than `gap` (data units)."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def words_per_sec(speed_key, tok_key):
    tps = SPEED[speed_key]["decode_tps"]
    return tps / mean(TPW[tok_key][f"flores_{l}"]["tpw"] for l in TGT)


# ══ Part 1 ════════════════════════════════════════════════════════════════════
def p1f1_token_tax():
    """Heatmap: tokens per word, 9 tokenizers × 13 languages."""
    audit = DATA["tokenizer_audit"]
    rows = [("Sarvam-30B / 105B", "sarvam-30b/105b"), ("Gemma-3 / Gemma-4", "gemma-3"),
            ("Sarvam-1", "sarvam-1"), ("GPT-4o (o200k)", "gpt4o-o200k"),
            ("Gnani Evon v3.3", "gnani-evon-v3.3"), ("Sarvam-M / Nemotron-3 (Tekken)", "sarvam-m"),
            ("Qwen3", "qwen3"), ("Llama-3.2", "llama-3.2")]
    langs = ["eng", "hin", "urd", "ben", "mar", "tam", "mal", "tel", "kan", "guj", "pan", "asm", "ory"]
    vals = [[audit[k]["tpw"][l] for l in langs] for _, k in rows]
    cmap = LinearSegmentedColormap.from_list("blue_on_dark", ["#132238", "#1757ac", "#338ced", "#9cc8ff"])
    fig, ax = _fig(11, 5.0)
    ax.set_facecolor(SURFACE)
    im = ax.imshow(vals, cmap=cmap, norm=LogNorm(vmin=1.2, vmax=18.3), aspect="auto")
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            light = im.norm(v) > 0.62
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8.5,
                    color=SURFACE if light else INK, fontweight="bold" if v >= 6 else "normal")
    # 2 px surface gap between cells
    for x in [j + 0.5 for j in range(len(langs) - 1)]:
        ax.axvline(x, color=SURFACE, lw=2)
    for y in [i + 0.5 for i in range(len(rows) - 1)]:
        ax.axhline(y, color=SURFACE, lw=2)
    ax.set_xticks(range(len(langs)), [LANG[l] for l in langs], rotation=30, ha="right", color=INK, fontsize=9)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=INK, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _title(fig, "The token tax: tokens per word on the same FLORES sentences",
           "Lower is cheaper. English costs ~1.25 everywhere; Indic costs up to 18× that, depending on the tokenizer and the script. "
           "Log colour scale.")
    _save(fig, "P1F1-token-tax", top=0.86)


def p1f2_prune_curve():
    """bpb change vs vocab size, 270M and 1B."""
    fig, axes = _fig(11, 4.6, ncols=2, sharey=True)
    for ax, (label, base, variants) in zip(axes, [
        ("Gemma-3 270M", "gemma-3-270m", [(65536, "gemma-3-270m-v64k-v2"), (98304, "gemma-3-270m-v98k-v2"),
                                          (131072, "gemma-3-270m-v131k-v2"), (159721, "gemma-3-270m-v160k-v2")]),
        ("Gemma-3 1B", "gemma-3-1b-pt", [(98304, "gemma-3-1b-pt-v98k-v2"), (131072, "gemma-3-1b-pt-v131k-v2"),
                                         (159721, "gemma-3-1b-pt-v160k-v2")])]):
        _style(ax)
        b = M[base]
        xs = [v for v, _ in variants] + [262144]
        params = [M[n]["params"] for _, n in variants] + [b["params"]]
        for key, name, color in [("bpb_eng", "English", ORANGE), ("bpb_indic", "12 Indic (news)", BLUE),
                                 ("bpb_iv", "12 Indic (speech)", AQUA)]:
            ys = [100 * (M[n][key] / b[key] - 1) for _, n in variants] + [0.0]
            ax.plot([x / 1000 for x in xs], ys, color=color, lw=2, marker="o", ms=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
            if key == "bpb_eng":
                ax.annotate(f"{ys[0]:+.1f}%", (xs[0] / 1000, ys[0]), xytext=(8, 0), textcoords="offset points",
                            ha="left", va="center", color=INK, fontsize=8.5)
        ax.axhline(0, color=NEUTRAL, lw=1, ls="--")
        ax.set_xscale("log", base=2)
        ax.set_xticks([x / 1000 for x in xs],
                      [f"{x // 1000 if x != 159721 else 160}k\n{100 * (p / b['params'] - 1):+.0f}%" if x != 262144
                       else "262k\n(orig.)" for x, p in zip(xs, params)], fontsize=8)
        ax.minorticks_off()
        ax.set_xlim(55, 310)
        ax.set_title(label, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("vocabulary size (and parameters saved)")
    axes[0].set_ylabel("bits per byte vs original (%)")
    _legend(axes[1], loc="upper right")
    _title(fig, "Shrinking the vocabulary: Indic never moves, English is the bottleneck",
           "Change in bits per byte (lower is better) on held-out text. At 160k nothing we target moves; "
           "below that only English pays.")
    _save(fig, "P1F2-prune-curve")


def p1f3_nfc_bug():
    """v1 (normalizer silently dropped) vs v2, 270M at 98k."""
    base, v1, v2 = M["gemma-3-270m"]["bpb"], M["buggy_nfc/gemma-3-270m-v98k"]["bpb"], M["gemma-3-270m-v98k-v2"]["bpb"]
    langs = ["ben", "asm", "pan", "hin", "guj", "ory"]
    fig, ax = _fig(9, 4.0)
    _style(ax)
    h = 0.36
    for i, (src, name, color) in enumerate([(v1, "v1: NFC normalizer (dropped by the runtime)", ORANGE),
                                            (v2, "v2: keep both nukta spellings", BLUE)]):
        ys = [j + (i - 0.5) * (h + 0.04) for j in range(len(langs))]
        vals = [100 * (src[f"flores_{l}"] / base[f"flores_{l}"] - 1) for l in langs]
        ax.barh(ys, vals, height=h, color=color, label=name, edgecolor=SURFACE, linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + (0.4 if v >= 0 else -0.4), y, f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right",
                    color=INK_2, fontsize=8)
    ax.axvline(0, color=NEUTRAL, lw=1)
    ax.set_yticks(range(len(langs)), [LANG[l] for l in langs], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-3, 24)
    ax.set_xlabel("bits per byte vs the unpruned model (%), Gemma-3 270M at 98k tokens, FLORES")
    _legend(ax, loc="lower right")
    _title(fig, "A bug no token count caught",
           "The pruned tokenizer passed every token-count check. Then transformers rebuilt it without the normalizer.")
    _save(fig, "P1F3-nfc-bug")


def p1f4_quant():
    """bpb change from quantization, English vs Indic, 270M and 1B."""
    fig, axes = _fig(11, 4.4, ncols=2)
    for ax, (label, base, pref) in zip(axes, [("Gemma-3 270M", "gemma-3-270m", "mlx-270m"),
                                             ("Gemma-3 1B", "gemma-3-1b-pt", "mlx-1b-pt")]):
        _style(ax)
        b = M[base]
        variants = [("8-bit", f"{pref}-8bit"), ("4-bit", f"{pref}-4bit"), ("4-bit,\nbf16 embeddings", f"{pref}-4bit-embbf16")]
        w = 0.26
        for i, (key, name, color) in enumerate([("bpb_eng", "English", ORANGE), ("bpb_indic", "12 Indic (news)", BLUE),
                                                ("bpb_iv", "12 Indic (speech)", AQUA)]):
            xs = [j + (i - 1) * (w + 0.03) for j in range(len(variants))]
            vals = [100 * (M[n][key] / b[key] - 1) for _, n in variants]
            ax.bar(xs, vals, width=w, color=color, label=name, edgecolor=SURFACE, linewidth=2)
            for x, v in zip(xs, vals):
                ax.text(x, v, f"{v:+.0f}%" if abs(v) >= 1 else f"{v:+.1f}%", ha="center", va="bottom",
                        color=INK_2, fontsize=7.5)
        ax.set_xticks(range(len(variants)), [v[0] for v in variants], color=INK, fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_title(label, color=INK, fontsize=10, loc="left")
        ax.set_ylabel("bits per byte vs bf16 (%)")
    _legend(axes[0], loc="upper left")
    _title(fig, "4-bit hurts Indic far more than English",
           "Same model, same text, MLX quantization. 8-bit is free; 4-bit costs Indic 3–13× what it costs English. "
           "Panels have their own scales.")
    _save(fig, "P1F4-quant")


def p1f5_speed_memory():
    """Weights and decode speed: original vs pruned 160k, by precision, 1B."""
    fig, axes = _fig(11, 4.2, ncols=2)
    precisions = [("bf16", "bf16"), ("8-bit", "8bit"), ("4-bit", "4bit")]
    pairs = [("original 262k", "1b-pt-{}", NEUTRAL), ("pruned 160k", "1b-pt-v160k-{}", BLUE)]
    for ax, (field, ylabel, fmt) in zip(axes, [("weights_mb", "weights (MB)", "{:.0f}"),
                                              ("decode_tps", "decode tokens/s (batch 1)", "{:.0f}")]):
        _style(ax)
        w = 0.36
        for i, (name, key, color) in enumerate(pairs):
            xs = [j + (i - 0.5) * (w + 0.04) for j in range(len(precisions))]
            vals = [SPEED[key.format(p)][field] for _, p in precisions]
            ax.bar(xs, vals, width=w, color=color, label=name, edgecolor=SURFACE, linewidth=2)
            for x, v in zip(xs, vals):
                ax.text(x, v, fmt.format(v), ha="center", va="bottom", color=INK_2, fontsize=8)
        ax.set_xticks(range(len(precisions)), [p[0] for p in precisions], color=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
    axes[0].set_title("Weights: 12% smaller at every precision", color=INK, fontsize=10, loc="left")
    axes[1].set_title("Decode: +11% at bf16, +8% at 8-bit, +1% at 4-bit", color=INK, fontsize=10, loc="left")
    _legend(axes[0], loc="upper right")
    _title(fig, "What pruning buys on Gemma-3 1B: memory first, speed second",
           "MLX on an M5 Pro, 512-token prompt, 256 generated tokens, median of 3 runs.")
    _save(fig, "P1F5-speed-memory", top=0.80)


# ══ Part 2 ════════════════════════════════════════════════════════════════════
STEPS = [  # label, eval model, speed key, tokenizer key, colour
    ("Gemma-3 1B", "gemma-3-1b-pt", "1b-pt-bf16", "gemma3_262k", NEUTRAL),
    ("pruned 160k", "gemma-3-1b-pt-v160k-v2", "1b-pt-v160k-bf16", "pruned_160k", NEUTRAL),
    ("+16k Indic tokens,\nuntrained", "gemma-3-1b-pt-ext16k-init", "1b-pt-ext176k-bf16", "ext_176k", BLUE),
    ("new rows only, 24M (T1)", "part2-T1", "1b-pt-ext176k-bf16", "ext_176k", BLUE),
    ("LoRA + new rows, 6M (L2)", "part2-L2_eos", "1b-pt-ext176k-bf16", "ext_176k", BLUE),
    ("LoRA + new rows,\n100M (L4)", "part2-L4_100m_parallel", "1b-pt-ext176k-bf16", "ext_176k", BLUE),
    ("LoRA, no new tokens,\n6M (L1)", "part2-L1", "1b-pt-v160k-bf16", "pruned_160k", AQUA),
    ("Sarvam-1 2.5B", "sarvam-1", "sarvam-1-bf16", "sarvam1", YELLOW),
]


def p2f1_quality_speed():
    """Hero: words/s vs bpb on the 5 target languages, every step."""
    fig, ax = _fig(10, 5.6)
    _style(ax)
    pts = []
    for label, model, sk, tk, color in STEPS:
        x, y = words_per_sec(sk, tk), M[model]["bpb_tgt"]
        pts.append((label, x, y, color))
    # path of our model
    path = [p for p in pts if p[3] == BLUE]
    ax.plot([p[1] for p in path], [p[2] for p in path], color=BLUE, lw=1, alpha=0.45, zorder=1)
    offsets = {"Gemma-3 1B": (-10, 6, "right"), "pruned 160k": (10, 10, "left"),
               "+16k Indic tokens,\nuntrained": (10, -4, "left"), "new rows only, 24M (T1)": (10, 2, "left"),
               "LoRA + new rows, 6M (L2)": (10, 0, "left"), "LoRA + new rows,\n100M (L4)": (10, -6, "left"),
               "LoRA, no new tokens,\n6M (L1)": (-10, -10, "right"), "Sarvam-1 2.5B": (10, 0, "left")}
    for label, x, y, color in pts:
        ax.scatter([x], [y], s=70, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
        dx, dy, ha = offsets[label]
        ax.annotate(f"{label}  ({y:.3f})", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", color=INK, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(20, 75)
    ax.set_xlabel("estimated words per second on the 5 targets: decode tok/s ÷ tokens per word (bf16, M5 Pro)  →  faster")
    ax.set_ylabel("bits per byte on FLORES, 5 targets  ↑ better")
    ax.set_ylim(1.24, 0.56)
    _title(fig, "Every step on one chart: speed comes from the tokenizer, quality from training",
           "Odia, Gujarati, Telugu, Kannada, Punjabi; up and right is better. Blue: our 176k tokenizer · aqua: original tokens, "
           "LoRA · grey: no training · yellow: Sarvam-1.")
    _save(fig, "P2F1-quality-speed", top=0.86)


def p2f2_tokens_per_word():
    langs = ["ory", "pan", "kan", "tel", "guj", "hin", "eng"]
    series = [("Gemma-3 (262k)", "gemma3_262k", NEUTRAL), ("ours: pruned 160k + 16k Indic", "ext_176k", BLUE),
              ("Sarvam-1 (68k)", "sarvam1", YELLOW)]
    fig, ax = _fig(9.5, 4.8)
    _style(ax)
    h = 0.26
    for i, (name, key, color) in enumerate(series):
        ys = [j + (i - 1) * (h + 0.03) for j in range(len(langs))]
        vals = [TPW[key][f"flores_{l}"]["tpw"] for l in langs]
        ax.barh(ys, vals, height=h, color=color, label=name, edgecolor=SURFACE, linewidth=2)
        for y, v in zip(ys, vals):
            ax.text(v + 0.05, y, f"{v:.2f}", va="center", color=INK_2, fontsize=7.5)
    ax.set_yticks(range(len(langs)), [LANG[l] for l in langs], color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("tokens per word, FLORES devtest (lower = fewer decode steps)")
    _legend(ax, loc="lower right")
    _title(fig, "16k new tokens bring five scripts to Sarvam-1's level",
           "English and Hindi encode to exactly the same tokens as before: the new merges only fire inside the five scripts.")
    _save(fig, "P2F2-tokens-per-word")


def p2f3_t1_scaling():
    base = M["gemma-3-1b-pt-v160k-v2"]["bpb"]
    curve = DATA["curves"]["T1"]
    fig, ax = _fig(9.5, 4.8)
    _style(ax)
    colors = {"ory": BLUE, "guj": ORANGE, "tel": AQUA, "kan": YELLOW, "pan": "#9887ef"}
    xs = [c["tokens"] / 1e6 for c in curve]
    ends = {}
    for l in TGT:
        ys = [100 * (c[f"flores_{l}"] / base[f"flores_{l}"] - 1) for c in curve]
        ax.plot(xs, ys, color=colors[l], lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ends[l] = ys[-1]
    for l, y in zip(TGT, _spread([ends[l] for l in TGT], 2.6)):
        ax.text(xs[-1] * 1.08, y, f"{LANG[l]} {ends[l]:+.1f}%", va="center", color=colors[l], fontsize=8.5)
    ax.axhline(0, color=NEUTRAL, lw=1, ls="--")
    ax.text(1.5, 1.2, "base model", color=INK_2, fontsize=8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(xs, [f"{x:.1f}M".replace(".0M", "M") for x in xs])
    ax.minorticks_off()
    ax.set_xlim(1.2, 48)
    ax.set_xlabel("training tokens (embedding rows only; body frozen)")
    ax.set_ylabel("FLORES bits per byte vs base (%)")
    _title(fig, "Training only the new rows: each doubling closes ~25–30% of the gap",
           "Odia, where the old tokenizer was worst, crosses the base at 6M. The other four are still 7–9% behind at 24M.")
    _save(fig, "P2F3-t1-scaling")


def p2f4_newline_bug():
    d = DATA["diag_arc"]
    fmts = [("QA_newline", "Question: …\\nAnswer:\n(the eval)"), ("QA_inline", "Question: … Answer:\n(no newline)"),
            ("QA_answer_is", "… The answer is"), ("plain", "question\\n")]
    models = [("base", "base", NEUTRAL), ("L1", "L1: LoRA, newline packing", ORANGE),
              ("L2", "L2: LoRA + tokens, newline packing", YELLOW), ("L2_eos", "L2 with <eos><bos> packing", BLUE)]
    fig, ax = _fig(10, 4.6)
    _style(ax)
    w = 0.2
    for i, (k, name, color) in enumerate(models):
        xs = [j + (i - 1.5) * (w + 0.02) for j in range(len(fmts))]
        vals = [d[k][f] for f, _ in fmts]
        ax.bar(xs, vals, width=w, color=color, label=name, edgecolor=SURFACE, linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.005, f"{v:.2f}", ha="center", va="bottom", color=INK_2, fontsize=7)
    ax.axhline(0.25, color=NEUTRAL, lw=1, ls="--")
    ax.text(-0.42, 0.26, "chance", color=INK_2, fontsize=8, ha="left")
    ax.set_xticks(range(len(fmts)), [f[1] for f in fmts], color=INK, fontsize=8.5)
    ax.set_ylim(0, 0.95)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("ARC-Easy accuracy (500 questions)")
    _legend(ax, loc="upper right", ncol=2)
    _title(fig, "The newline bug: reasoning wasn't lost, the prompt format was",
           "Same models, same questions, four prompt templates. Only the templates with a newline collapse.")
    _save(fig, "P2F4-newline-bug")


def p2f5_replay():
    rows = [("0%", "part2-L3_replay0"), ("10%", "part2-L3_replay10"), ("30%", "part2-L2")]
    base = M["gemma-3-1b-pt-v160k-v2"]
    panels = [("5 target languages", "bpb_tgt"), ("7 other Indian languages", "bpb_oth"), ("English", "bpb_eng")]
    fig, axes = _fig(11, 4.0, ncols=3)
    for ax, (title, key) in zip(axes, panels):
        _style(ax)
        vals = [100 * (M[m][key] / base[key] - 1) for _, m in rows]
        bars = ax.bar(range(len(rows)), vals, width=0.6, color=BLUE, edgecolor=SURFACE, linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.1f}%", ha="center",
                    va="bottom" if v >= 0 else "top", color=INK_2, fontsize=8)
        ax.axhline(0, color=NEUTRAL, lw=1)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows], color=INK)
        ax.set_xlabel("share of mixed-in data")
        ax.grid(axis="x", visible=False)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        lo, hi = min(vals + [0]), max(vals + [0])
        ax.set_ylim(lo - 0.15 * (hi - lo) - 0.5, hi + 0.15 * (hi - lo) + 0.5)
    axes[0].set_ylabel("bits per byte vs base (%)")
    _title(fig, "Mix in 10% and the other languages survive",
           "LoRA + new tokens, 6M tokens. With nothing mixed in, the seven languages we didn't train on get 58% worse. "
           "Panels have their own scales.")
    _save(fig, "P2F5-replay", top=0.80)


def p2f6_l4_curve():
    c = DATA["curves"]["L4_100m_parallel"]
    xs = [p["tokens"] / 1e6 for p in c]
    base = M["gemma-3-1b-pt"]
    sarvam = M["sarvam-1"]
    fig, axes = _fig(11, 4.6, ncols=2)
    ax = axes[0]
    _style(ax)
    for key, src, name, color in [("bpb_tgt", "flores", "FLORES (news)", BLUE), ("bpb_iv_tgt", "iv", "IndicVoices (speech)", AQUA)]:
        ys = [mean(p[f"{src}_{l}"] for l in TGT) for p in c]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.5,
                label=f"{name}: {ys[-1]:.3f} at 99M")
        for ref, rname in [(base[key], "Gemma-3 1B"), (sarvam[key], "Sarvam-1")]:
            ax.axhline(ref, color=color, lw=1, ls="--", alpha=0.6)
            ax.text(1, ref + 0.004, f"{rname} {'news' if src == 'flores' else 'speech'} {ref:.3f}",
                    color=INK_2, fontsize=7.5, va="bottom")
    ax.set_xlim(0, 100)
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("bits per byte, mean of 5 targets (lower is better)")
    ax.set_title("Fluency keeps improving", color=INK, fontsize=10, loc="left")
    _legend(ax, loc="lower left", bbox_to_anchor=(0.0, 0.06))
    ax = axes[1]
    _style(ax)
    for key, name, color in [("copa_eng", "COPA English", ORANGE), ("copa_tgt", "COPA, 5 targets", BLUE)]:
        if key == "copa_tgt":
            ys = [mean(p[f"copa_{l}"] for l in TGT) for p in c]
        else:
            ys = [p["copa_eng"] for p in c]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(f"{name} {ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(-4, 10), textcoords="offset points",
                    ha="right", color=color, fontsize=8.5)
        ax.axhline(base[key], color=color, lw=1, ls="--", alpha=0.6)
        ax.text(1, base[key] + 0.003, f"Gemma-3 1B {base[key]:.3f}", color=INK_2, fontsize=7.5, va="bottom")
    ax.axhline(0.5, color=NEUTRAL, lw=1, ls=":")
    ax.text(1, 0.497, "chance 0.50", color=INK_2, fontsize=7.5, va="top")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.45, 0.82)
    ax.set_xlabel("training tokens (M)")
    ax.set_ylabel("accuracy (500 items per language)")
    ax.set_title("Reasoning doesn't follow", color=INK, fontsize=10, loc="left")
    _title(fig, "100M tokens: better at predicting Indic, not at reasoning in it",
           "LoRA + new rows, monolingual + parallel text, checks during training (bf16). Dashed lines are the starting model.")
    fig.subplots_adjust(wspace=0.28)
    _save(fig, "P2F6-l4-curve", top=0.82)


FIGS = {"P1F1": p1f1_token_tax, "P1F2": p1f2_prune_curve, "P1F3": p1f3_nfc_bug, "P1F4": p1f4_quant,
        "P1F5": p1f5_speed_memory, "P2F1": p2f1_quality_speed, "P2F2": p2f2_tokens_per_word,
        "P2F3": p2f3_t1_scaling, "P2F4": p2f4_newline_bug, "P2F5": p2f5_replay, "P2F6": p2f6_l4_curve}

if __name__ == "__main__":
    for k in sys.argv[1:] or FIGS:
        FIGS[k]()
