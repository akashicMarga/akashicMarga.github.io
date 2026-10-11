"""
Figures for the Qwen3-TTS-on-MLX post (Part 4 of the speech series).

Every data-driven figure reads `_data/qwen3tts_mlx_ledger.csv`. If the ledger has
no rows for a figure, the figure is rendered as an explicit PLACEHOLDER panel
(same filename), so the draft always builds but never shows invented numbers.
Re-run after adding rows and the placeholders disappear.

Roofline predictions (F3, and the table printed by `--predict`) are derived from
the published Qwen3-TTS-12Hz-0.6B config, not measured. They are always drawn
as predictions.

Usage:
    python assets/charts/qwen3tts_mlx_figures.py            # render all figures
    python assets/charts/qwen3tts_mlx_figures.py F3 F9      # render some
    python assets/charts/qwen3tts_mlx_figures.py --predict  # print roofline table

Output: assets/images/qwen3tts-mlx/qwen3tts-mlx-F<n>-<slug>.png
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LEDGER = ROOT / "_data" / "qwen3tts_mlx_ledger.csv"
OUT = ROOT / "assets" / "images" / "qwen3tts-mlx"

# ── Palette ───────────────────────────────────────────────────────────────────
# Surface matches the Manim GIFs (#0d1117). Categorical slots are the dataviz
# reference dark steps, validated on #0d1117 (all six checks pass, worst CVD
# ΔE 9.4). Identity is never colour-alone: every series is also direct-labelled
# or carries a marker shape / hatch.
SURFACE = "#0d1117"
INK = "#e6edf3"          # primary text
INK_2 = "#8b949e"        # secondary text
GRID = "#21262d"
SERIES = ["#3987e5", "#d95926", "#199e70"]   # blue, orange, aqua — fixed order
REJECTED = "#6e7681"     # neutral grey + hatch, never a series hue
BUDGET = "#c9d1d9"       # the 80 ms per-frame budget line

PRECISIONS = ["bf16", "q8", "q4"]            # fixed colour order
DEVICES = ["M1", "M5 Pro"]
MARKERS = {"M1": "o", "M5 Pro": "s"}

# ── Roofline model (PREDICTION) ───────────────────────────────────────────────
# Source: https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/blob/main/config.json
TALKER = dict(layers=28, hidden=1024, inter=3072, n_q=16, n_kv=8, head_dim=128, vocab=3072)
CODE_PRED = dict(layers=5, hidden=1024, inter=3072, n_q=16, n_kv=8, head_dim=128, vocab=2048)
CP_STEPS = 15            # residual codebooks, one sequential code-predictor pass each
FRAME_RATE_HZ = 12.5     # 24 kHz / 1920 samples per frame
BUDGET_MS = 1000 / FRAME_RATE_HZ

# Bytes per weight. MLX affine quantisation, group 64, one bf16 scale + one bf16
# bias per group: 8 + 32/64 = 8.5 bits (q8), 4 + 32/64 = 4.5 bits (q4).
BYTES_PER_PARAM = {"bf16": 2.0, "q8": 8.5 / 8, "q4": 4.5 / 8}

# Peak bandwidth (GB/s) and the decode utilisation range I measured on M1 in
# the March post (65–69%). Applying the M1 figure to M5 Pro is an assumption.
BANDWIDTH = {"M1": 68.25, "M5 Pro": 307.0}
UTIL_LO, UTIL_HI = 0.65, 0.69

KV_BYTES = 2  # KV cache kept in bf16 regardless of weight precision (assumption)


def _layer_params(c):
    attn = c["hidden"] * c["n_q"] * c["head_dim"] * 2 + c["hidden"] * c["n_kv"] * c["head_dim"] * 2
    mlp = 3 * c["hidden"] * c["inter"]
    return attn + mlp


def talker_params_per_step():
    # 28 decoder layers + codec head. Embedding lookups read one row: ignored.
    return TALKER["layers"] * _layer_params(TALKER) + TALKER["hidden"] * TALKER["vocab"]


def code_pred_params_per_step():
    # 5 layers + the one lm_head used at that step (15 heads exist, one per codebook).
    return CODE_PRED["layers"] * _layer_params(CODE_PRED) + CODE_PRED["hidden"] * CODE_PRED["vocab"]


def kv_bytes_per_token(c):
    return c["layers"] * 2 * c["n_kv"] * c["head_dim"] * KV_BYTES


def predict(precision, device, context_tokens=275):
    """Predicted ms per frame (Talker step + 15 code-predictor steps).

    context_tokens: Talker KV length at the frame being predicted. 275 ≈ a
    ~150-token prompt plus 125 frames (10 s of audio).
    Returns dict of GB read and ms at 100% / realistic utilisation.
    """
    bpp = BYTES_PER_PARAM[precision]
    talker_gb = (talker_params_per_step() * bpp + kv_bytes_per_token(TALKER) * context_tokens) / 1e9
    cp_gb = CP_STEPS * (code_pred_params_per_step() * bpp + kv_bytes_per_token(CODE_PRED) * 8) / 1e9
    bw = BANDWIDTH[device]
    total = talker_gb + cp_gb
    return dict(
        talker_gb=talker_gb, cp_gb=cp_gb, total_gb=total,
        ms_peak=total / bw * 1e3,
        ms_lo=total / (bw * UTIL_HI) * 1e3,
        ms_hi=total / (bw * UTIL_LO) * 1e3,
        talker_ms_peak=talker_gb / bw * 1e3,
        cp_ms_peak=cp_gb / bw * 1e3,
    )


def print_predictions():
    print(f"Talker params/step {talker_params_per_step()/1e6:.1f}M · "
          f"code predictor params/step {code_pred_params_per_step()/1e6:.1f}M × {CP_STEPS}")
    print(f"{'device':8} {'prec':5} {'talker GB':>9} {'CP GB':>6} {'ms@100%':>8} "
          f"{'ms@65-69%':>11} {'×RT@65-69%':>12}")
    for d in DEVICES:
        for p in PRECISIONS:
            r = predict(p, d)
            print(f"{d:8} {p:5} {r['talker_gb']:9.3f} {r['cp_gb']:6.3f} {r['ms_peak']:8.1f} "
                  f"{r['ms_lo']:5.1f}–{r['ms_hi']:<5.1f} "
                  f"{BUDGET_MS / r['ms_hi']:5.1f}–{BUDGET_MS / r['ms_lo']:<5.1f}")


# ── Ledger ────────────────────────────────────────────────────────────────────
NUMERIC = {"batch_size", "n_prompts", "n_seeds", "audio_s", "rtf", "ttfp_ms", "talker_ms_step",
           "mtp_ms_step", "codec_ms", "snr_db", "peak_mem_gb", "cer_capped", "wilcoxon_p",
           "dnsmos_ovrl", "spk_sim"}


def load_ledger():
    if not LEDGER.exists():
        return []
    rows = []
    with LEDGER.open() as f:
        for r in csv.DictReader(f):
            for k in NUMERIC:
                v = (r.get(k) or "").strip()
                r[k] = float(v) if v else None
            rows.append(r)
    return rows


def frame_ms(r):
    """Measured ms per frame = Talker step + all code-predictor steps (as logged)."""
    if r["talker_ms_step"] is None or r["mtp_ms_step"] is None:
        return None
    return r["talker_ms_step"] + r["mtp_ms_step"]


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
    fig, axes = plt.subplots(figsize=(w, h), facecolor=SURFACE, **kw)
    return fig, axes


def _title(fig, text, sub=None, kind=None):
    fig.text(0.02, 0.965, text, color=INK, fontsize=13, fontweight="bold", va="top")
    if sub:
        fig.text(0.02, 0.905, sub, color=INK_2, fontsize=9.5, va="top")
    if kind:
        fig.text(0.98, 0.965, kind.upper(), color=INK_2, fontsize=8.5, va="top", ha="right",
                 bbox=dict(boxstyle="round,pad=0.3", fc=SURFACE, ec=GRID))


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
    print(f"  -> {path.relative_to(ROOT)}")


def _placeholder(name, title, needs):
    fig, ax = _fig(9, 4.2)
    _title(fig, title, kind="placeholder")
    ax.set_facecolor(SURFACE)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.04, 0.08), 0.92, 0.72, boxstyle="round,pad=0.01",
                                transform=ax.transAxes, fc=SURFACE, ec=GRID, ls="--", lw=1.2))
    ax.text(0.5, 0.52, "Awaiting measurements", transform=ax.transAxes, ha="center",
            color=INK, fontsize=15)
    ax.text(0.5, 0.36, f"No ledger rows yet for: {needs}", transform=ax.transAxes, ha="center",
            color=INK_2, fontsize=10)
    ax.text(0.5, 0.24, "_data/qwen3tts_mlx_ledger.csv", transform=ax.transAxes, ha="center",
            color=INK_2, fontsize=9, family="monospace")
    fig.subplots_adjust(top=0.86)
    _save(fig, name)


# ── F1: pipeline + 80 ms budget (schematic) ──────────────────────────────────
def fig_f1():
    fig, ax = _fig(10, 3.9)
    _title(fig, "One 80 ms frame of Qwen3-TTS-12Hz",
           "Talker predicts codebook 0; the code predictor runs 15 sequential passes for codebooks 1–15",
           kind="schematic")
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, w, label, sub, color):
        ax.add_patch(FancyBboxPatch((x, 18), w, 11, boxstyle="round,pad=0.4",
                                    fc=SURFACE, ec=color, lw=1.6))
        ax.text(x + w / 2, 25.6, label, ha="center", va="center", color=INK, fontsize=10)
        ax.text(x + w / 2, 21.0, sub, ha="center", va="center", color=INK_2, fontsize=8)

    box(1, 12, "text", "Devanagari", INK_2)
    box(17, 17, "Talker step", "28 layers · cb0", SERIES[0])
    # code predictor as 15 small ticks
    ax.add_patch(FancyBboxPatch((38, 18), 27, 11, boxstyle="round,pad=0.4",
                                fc=SURFACE, ec=SERIES[1], lw=1.6))
    ax.text(51.5, 26.4, "code predictor × 15", ha="center", va="center", color=INK, fontsize=10)
    for i in range(15):
        ax.add_patch(Rectangle((39.2 + i * 1.66, 19.4), 1.2, 3.2, fc=SERIES[1], ec="none", alpha=0.8))
    box(69, 15, "codec decode", "causal, 1920 smp", SERIES[2])
    box(88, 11, "audio", "80 ms", INK_2)
    for x0, x1 in [(13.4, 16.6), (34.4, 37.6), (65.4, 68.6), (84.4, 87.6)]:
        ax.annotate("", (x1, 23.5), (x0, 23.5),
                    arrowprops=dict(arrowstyle="->", color=INK_2, lw=1.2))
    # feedback arrow: all 16 codes become next Talker input
    ax.annotate("", (25.5, 30.2), (51.5, 30.2),
                arrowprops=dict(arrowstyle="->", color=INK_2, lw=1, ls="--",
                                connectionstyle="arc3,rad=0.35"))
    ax.text(38.5, 36.4, "sum of 16 code embeddings → next Talker input", ha="center",
            color=INK_2, fontsize=8)
    # budget bar
    ax.add_patch(Rectangle((17, 7), 52, 3.2, fc=BUDGET, ec="none", alpha=0.25))
    ax.text(43, 8.6, "real-time budget: Talker + 15 passes (+ amortised decode) ≤ 80 ms per frame",
            ha="center", va="center", color=INK, fontsize=9)
    fig.subplots_adjust(top=0.84, bottom=0.02, left=0.01, right=0.99)
    _save(fig, "qwen3tts-mlx-F1-pipeline.png")


# ── F3: roofline ceilings (predicted) + measured points ──────────────────────
def fig_f3(rows):
    fig, ax = _fig(9.6, 4.8)
    # Measured markers: the accepted chain only (Talker step + code-predictor frame, instrumented pass)
    chain = {"grpo-merge-q8": "merged q8", "grpo-m8-cpc": "+ compiled CP"}
    measured = [r for r in rows if r["config_id"] in chain and frame_ms(r) is not None]
    _title(fig, "Predicted ms per frame vs. the 80 ms budget",
           "Bars: bandwidth ceiling (100%) to realistic (65–69%). "
           + ("Markers: measured, accepted chain (instrumented pass)." if measured else "No measured points yet."),
           kind="predicted + measured" if measured else "predicted")
    _style(ax)
    y, labels, ys_for = 0, [], {}
    for d in DEVICES:
        for i, p in enumerate(PRECISIONS):
            r = predict(p, d)
            ax.plot([r["ms_peak"], r["ms_hi"]], [y, y], color=SERIES[i], lw=7,
                    solid_capstyle="round", alpha=0.45)
            ax.plot([r["ms_lo"], r["ms_hi"]], [y, y], color=SERIES[i], lw=7, solid_capstyle="round")
            label = f"{r['ms_lo']:.1f}–{r['ms_hi']:.1f} ms"
            if r["ms_hi"] * 1.6 > BUDGET_MS:   # keep the label off the budget line
                ax.text(r["ms_peak"] / 1.07, y, label, va="center", ha="right", color=INK_2, fontsize=8.5)
            else:
                ax.text(r["ms_hi"] * 1.07, y, label, va="center", color=INK_2, fontsize=8.5)
            ys_for[(d, p)] = y
            labels.append(f"{d} · {p}")
            y += 1
        y += 0.6
    for k, m in enumerate(measured):
        yy = ys_for[(m["device"], "q8")] + (0.22 if k % 2 else -0.22)
        ax.plot(frame_ms(m), yy, MARKERS.get(m["device"], "s"), ms=8, mfc=SURFACE, mec=INK, mew=1.6)
        ax.annotate(f"{chain[m['config_id']]} {frame_ms(m):.1f} ms", (frame_ms(m), yy), xytext=(8, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=8)
    ys = [i + (0.6 if i >= 3 else 0) for i in range(6)]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, color=INK)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlim(1, 200)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.axvline(BUDGET_MS, color=BUDGET, lw=1.2, ls="--")
    ax.text(BUDGET_MS * 1.05, 2.8, "80 ms budget\n(12.5 Hz)", color=INK, fontsize=8.5, va="center")
    ax.set_xlabel("ms per frame (Talker + 15 code-predictor passes), log scale")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(top=0.84, left=0.15, right=0.97, bottom=0.13)
    _save(fig, "qwen3tts-mlx-F3-roofline.png")


# ── F7: codec decoder ladder (measured) ──────────────────────────────────────
def fig_f7(rows):
    name = "qwen3tts-mlx-F7-decoder-ladder.png"
    rs = [r for r in rows if r["lever"] == "codec" and r["codec_ms"] is not None]
    if not rs:
        return _placeholder(name, "Codec decoder ladder on MLX", "lever=codec (codec_ms, snr_db)")
    fig, axes = _fig(9.6, 4.6, ncols=len({r["device"] for r in rs}), squeeze=False)
    _title(fig, "Codec decoder ladder on MLX",
           "Decode time for a fixed clip; label shows SNR vs. the reference decode", kind="measured")
    for ax, d in zip(axes[0], [x for x in DEVICES if any(r["device"] == x for r in rs)]):
        _style(ax)
        dr = [r for r in rs if r["device"] == d]
        xs = range(len(dr))
        for x, r in zip(xs, dr):
            rej = r["decision"] == "rejected"
            ax.bar(x, r["codec_ms"], width=0.6, color=REJECTED if rej else SERIES[0],
                   hatch="///" if rej else None, edgecolor=SURFACE, linewidth=2)
            snr = f"{r['snr_db']:.1f} dB" if r["snr_db"] is not None else "ref"
            ax.text(x, r["codec_ms"], f"{r['codec_ms']:.0f} ms\n{snr}", ha="center",
                    va="bottom", color=INK, fontsize=8)
        ax.set_xticks(list(xs))
        ax.set_xticklabels([r["change"] for r in dr], rotation=20, ha="right", color=INK, fontsize=8)
        ax.set_title(d, color=INK, fontsize=10)
        ax.set_ylabel("decode ms")
    fig.subplots_adjust(top=0.82, bottom=0.25)
    _save(fig, name)


# ── F8: speed vs capped CER, quality gate (measured) ─────────────────────────
def fig_f8(rows):
    name = "qwen3tts-mlx-F8-quant-gate.png"
    parent_id = "grpo-m8-cpc"
    by_id = {r["config_id"]: r for r in rows}
    parent = by_id.get(parent_id)
    rs = [r for r in rows if r["lever"] == "quant" and r["parent_config_id"] == parent_id
          and frame_ms(r) is not None and r["cer_capped"] is not None]
    if parent is None or frame_ms(parent) is None or not rs:
        return _placeholder(name, "Quantisation behind the quality gate",
                            "quant rows with parent grpo-m8-cpc (talker/mtp ms, cer_capped)")
    short = {"grpo-m8-cpc-cpq4": "CP 4-bit g64", "grpo-m8-cpc-cpq4g32": "CP 4-bit g32",
             "grpo-m8-cpc-cpmlpq4": "CP MLP 4-bit", "grpo-m8-cpc-talkermlpq4": "Talker MLP 4-bit"}
    fig, ax = _fig(9.0, 4.8)
    _title(fig, "4-bit variants vs. the q8 parent",
           "300 clips each, vs. the q8 parent (merged LoRA + compiled code predictor). Filled = accepted; hollow = not adopted",
           kind="measured")
    _style(ax)
    ax.axhline(parent["cer_capped"], color=BUDGET, lw=1.1, ls="--")
    ax.plot(frame_ms(parent), parent["cer_capped"], "o", ms=9, mfc=SERIES[0], mec=SERIES[0])
    ax.annotate("q8 parent", (frame_ms(parent), parent["cer_capped"]),
                xytext=(-8, 8), textcoords="offset points", ha="right", color=INK, fontsize=8.5)
    offsets = [(8, 6), (8, -12), (-8, 8), (-8, -12)]
    for k, r in enumerate(sorted(rs, key=frame_ms)):
        ok = r["decision"] == "accepted"
        ax.plot(frame_ms(r), r["cer_capped"], "s", ms=9, mfc=SERIES[1] if ok else SURFACE,
                mec=SERIES[1], mew=1.8)
        dx, dy = offsets[k % len(offsets)]
        ax.annotate(f"{short.get(r['config_id'], r['config_id'])} · {r['decision']}",
                    (frame_ms(r), r["cer_capped"]), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", color=INK_2, fontsize=8)
    ax.set_xlabel("ms per frame (Talker + code predictor, instrumented pass)")
    ax.set_ylabel("CER (capped at 1.0)")
    ax.margins(x=0.25, y=0.25)
    fig.subplots_adjust(top=0.84)
    _save(fig, name)


# ── F9: cumulative waterfall, rejected attempts hatched (measured) ───────────
ABBA = ROOT / "_data" / "qwen3tts_mlx_abba.json"
SHORT = {
    "grpo-loop-copy": "decode loop copied (control)", "grpo-devpen": "device-side rep. penalty",
    "grpo-async": "async eval", "grpo-merge-bf16": "LoRA merge → bf16", "grpo-merge-q8": "LoRA merge → q8",
    "grpo-m8-cpc": "compiled code-predictor frame", "grpo-m8-cpc-devpen": "device-side rep. penalty (2)",
    "grpo-m8-cpc-talker": "compiled Talker step", "grpo-m8-cpc-dec": "compiled codec decoder",
    "grpo-m8-cpc-cpq4": "CP 4-bit g64", "grpo-m8-cpc-cpq4g32": "CP 4-bit g32 (longer audio)",
    "grpo-m8-cpc-fuse": "fused QKV / gate-up", "grpo-m8-cpc-fastsamp": "fast top-k/top-p sampler",
    "grpo-m8-cpc-cpmlpq4": "CP MLP 4-bit", "grpo-m8-cpc-talkermlpq4": "Talker MLP 4-bit",
}
LADDER_LABELS = ["GRPO adapter\n(stock)", "+ LoRA merge\n→ q8", "+ compiled\nCP frame", "+ CP 4-bit\ng32"]
FLAGGED = ("CONTENTION", "SYSTEM SLOWDOWN", "CORRECTED")


def fig_f9(rows):
    name = "qwen3tts-mlx-F9-waterfall.png"
    by_id = {r["config_id"]: r for r in rows}
    tried = [r for r in rows if r["parent_config_id"] and r["parent_config_id"] in by_id
             and r["rtf"] and by_id[r["parent_config_id"]]["rtf"] and r["lever"] not in ("remeasure", "confirm", "batch")]
    if not ABBA.exists() or not tried:
        return _placeholder(name, "Baseline to final: every lever, in order",
                            "_data/qwen3tts_mlx_abba.json and ledger rows with parents")
    import json
    abba = json.loads(ABBA.read_text())
    steps = abba["steps"]
    base = steps[0]["rtf"]
    rtf_of = {st["key"]: st["rtf"] for st in steps}
    abba_steps = {"grpo-merge-q8": rtf_of["base"] / rtf_of["m8"],          # drift-corrected step ratios
                  "grpo-m8-cpc": rtf_of["m8"] / rtf_of["cpc"],
                  "grpo-m8-cpc-cpq4g32": rtf_of["cpc"] / rtf_of["g32"]}
    fig, (a1, a2) = _fig(11.5, 5.2, ncols=2, gridspec_kw={"width_ratios": [1, 1.35]})
    _title(fig, "Hindi Qwen3-TTS 0.6B on M5 Pro: what helped, what didn't",
           "Left: cumulative speed, drift-corrected (ABBA, mean of two passes). "
           "Right: each lever vs. its own parent (300-clip sweep rows; drift-prone, ABBA shown where measured)",
           kind="measured")
    for ax in (a1, a2):
        _style(ax)
    # left: the accepted ladder
    for i, st in enumerate(steps):
        speed = 1 / st["rtf"]
        off = st["status"] in ("pending-listening", "rejected")
        a1.bar(i, speed, width=0.62, color=SURFACE if off else SERIES[0], edgecolor=SERIES[1] if off else SERIES[0],
               linewidth=1.6 if off else 2, hatch="///" if off else None)
        a1.text(i, speed + 0.08, f"{speed:.2f}×\n({base / st['rtf']:.2f}× cum.)"
                + ("\nrejected" if st["status"] == "rejected" else "\nlistening\npending" if off else ""),
                ha="center", va="bottom", color=INK, fontsize=8)
    a1.set_xticks(range(len(steps)))
    a1.set_xticklabels(LADDER_LABELS[:len(steps)], color=INK, fontsize=8)
    a1.set_ylabel("× real-time (1 / RTF)")
    a1.set_ylim(0, max(1 / st["rtf"] for st in steps) * 1.4)
    # right: step ratio of every tried lever vs its parent
    tried.sort(key=lambda r: by_id[r["parent_config_id"]]["rtf"] / r["rtf"])
    for i, r in enumerate(tried):
        ratio = by_id[r["parent_config_id"]]["rtf"] / r["rtf"]
        dec = r["decision"]
        color = SERIES[0] if dec == "accepted" else (SERIES[1] if dec == "rejected" else REJECTED)
        a2.barh(i, ratio - 1, left=1, height=0.65, color=color, edgecolor=SURFACE, linewidth=1.5,
                hatch=None if dec == "accepted" else "///")
        flag = " †" if any(f in (r["notes"] or "") for f in FLAGGED) else ""
        abba_step = abba_steps.get(r["config_id"])
        extra = f"  (ABBA {abba_step:.2f}×)" if abba_step else ""
        a2.text(max(ratio, 1) + 0.01, i, f"{ratio:.2f}× {dec}{flag}{extra}", va="center", color=INK_2, fontsize=7.5)
    a2.set_yticks(range(len(tried)))
    a2.set_yticklabels([SHORT.get(r["config_id"], r["change"][:32]) for r in tried], color=INK, fontsize=8)
    a2.axvline(1.0, color=BUDGET, lw=1, ls="--")
    a2.set_xlabel("speed vs. parent (>1 = faster);  † = run flagged for contention / slowdown")
    lo = min(by_id[r["parent_config_id"]]["rtf"] / r["rtf"] for r in tried)
    hi = max(by_id[r["parent_config_id"]]["rtf"] / r["rtf"] for r in tried)
    a2.set_xlim(min(0.75, lo - 0.05), hi + 0.35)
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.06, right=0.95, wspace=0.55)
    _save(fig, name)


# ── F10: batch sweep (measured) ──────────────────────────────────────────────
def fig_f10(rows):
    import re
    name = "qwen3tts-mlx-F10-batch-sweep.png"
    rs = [r for r in rows if r["lever"] == "batch" and r["batch_size"] and r["rtf"]]
    if not rs:
        return _placeholder(name, "Batch sweep, G = 1 to 16", "lever=batch (batch_size, rtf)")

    def from_notes(r, key):
        m = re.search(key + r" ([0-9.]+)", r["notes"] or "")
        return float(m.group(1)) if m else None

    rs.sort(key=lambda r: r["batch_size"])
    g = [int(r["batch_size"]) for r in rs]
    thr = [r["batch_size"] / r["rtf"] if False else 1 / r["rtf"] for r in rs]   # aggregate audio-s per s
    step = [from_notes(r, "step") for r in rs]
    lat = [from_notes(r, "batch latency") for r in rs]
    fig, (a1, a2) = _fig(10.5, 4.6, ncols=2)
    _title(fig, "Batching G rollouts of one prompt (GRPO-shaped), held-out Hindi",
           "Merged q8 + compiled code predictor, group engine. Left: aggregate throughput. "
           "Right: ms per decode step (all G streams advance one frame)", kind="measured")
    for ax in (a1, a2):
        _style(ax)
        ax.set_xscale("log", base=2)
        ax.set_xticks(g)
        ax.set_xticklabels([str(x) for x in g])
        ax.set_xlabel("streams per batch G")
    a1.plot(g, thr, marker="o", color=SERIES[0], lw=2, ms=8)
    for x, y in zip(g, thr):
        a1.annotate(f"{y:.1f}\n({y / thr[0]:.2f}×)", (x, y), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=INK, fontsize=8)
    a1.set_ylabel("audio-seconds per wall-second")
    a1.set_ylim(0, max(thr) * 1.3)
    a2.plot(g, step, marker="s", color=SERIES[1], lw=2, ms=8)
    a2.plot(g, [step[0] * x for x in g], color=INK_2, lw=1, ls=":")
    a2.annotate("cost ∝ G\n(no amortisation)", (g[3], step[0] * g[3]), xytext=(-8, 0),
                textcoords="offset points", color=INK_2, fontsize=8, va="center", ha="right")
    for x, y in zip(g, step):
        a2.annotate(f"{y:.0f} ms", (x, y), xytext=(8, -12), textcoords="offset points",
                    ha="left", color=INK, fontsize=8)
    a2.set_ylabel("ms per decode step")
    a2.set_ylim(0, step[0] * g[3] * 1.12)
    fig.subplots_adjust(top=0.82, wspace=0.3, right=0.86)
    _save(fig, name)


# ── F11: single-stream MLX vs vLLM-Omni staged (schematic) ───────────────────
def fig_f11():
    fig, (a1, a2) = _fig(10, 4.6, nrows=2)
    _title(fig, "One loop vs. two stages",
           "Top: mlx-audio single stream, everything in one Python loop. "
           "Bottom: vLLM-Omni, Talker and Code2Wav as separate batched stages",
           kind="schematic")
    for ax in (a1, a2):
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 10)
        ax.axis("off")
    # top: serial
    x = 4
    for _ in range(4):
        a1.add_patch(Rectangle((x, 4), 10, 3, fc=SERIES[0], ec=SURFACE, lw=2))
        a1.text(x + 5, 5.5, "Talker", ha="center", va="center", color=SURFACE, fontsize=8)
        a1.add_patch(Rectangle((x + 10, 4), 6, 3, fc=SERIES[1], ec=SURFACE, lw=2))
        a1.text(x + 13, 5.5, "CP×15", ha="center", va="center", color=SURFACE, fontsize=7.5)
        x += 16
    a1.add_patch(Rectangle((x, 4), 8, 3, fc=SERIES[2], ec=SURFACE, lw=2))
    a1.text(x + 4, 5.5, "decode", ha="center", va="center", color=SURFACE, fontsize=8)
    a1.text(4, 8.6, "one stream: Talker → code predictor × 15 → … → decode chunk", color=INK, fontsize=9)
    # bottom: two stage lanes with batches
    a2.text(4, 9.2, "Stage 0 (Talker, batched over requests)", color=INK, fontsize=9)
    a2.text(4, 3.9, "Stage 1 (Code2Wav, own batch, own chunking)", color=INK, fontsize=9)
    for i in range(6):
        for j in range(3):
            a2.add_patch(Rectangle((4 + i * 15, 5.2 + j * 1.0), 13, 0.85, fc=SERIES[0], ec="none",
                                   alpha=0.9 - 0.2 * j))
    for i in range(3):
        a2.add_patch(Rectangle((20 + i * 26, 0.6), 22, 2.4, fc=SERIES[2], ec=SURFACE, lw=2))
        a2.text(31 + i * 26, 1.8, "300 frames + 25 left ctx", ha="center", va="center",
                color=SURFACE, fontsize=7.5)
    fig.subplots_adjust(top=0.82, bottom=0.02, left=0.01, right=0.99, hspace=0.25)
    _save(fig, "qwen3tts-mlx-F11-staged-vs-single.png")


FIGS = {
    "F1": lambda rows: fig_f1(),
    "F3": fig_f3,
    "F7": fig_f7,
    "F8": fig_f8,
    "F9": fig_f9,
    "F10": fig_f10,
    "F11": lambda rows: fig_f11(),
}


def main(argv):
    if "--predict" in argv:
        print_predictions()
        return
    rows = load_ledger()
    print(f"ledger: {len(rows)} rows")
    for key in (argv or FIGS):
        print(key)
        FIGS[key](rows)


if __name__ == "__main__":
    main(sys.argv[1:])
