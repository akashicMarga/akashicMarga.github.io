"""
Animation (F2, PREDICTED): one decode frame of Qwen3-TTS-12Hz-0.6B is a memory read.

Every 80 ms frame streams the Talker's weights from unified memory once, then the
code predictor's weights fifteen times (one sequential pass per residual
codebook). At q8 that is ~0.50 GB + 15 × ~0.086 GB ≈ 1.79 GB per frame. Divide
by bandwidth and you have the frame time — M1 (68 GB/s) vs M5 Pro (307 GB/s).

Numbers come from `python assets/charts/qwen3tts_mlx_figures.py --predict`
(config-derived roofline, 65–69% utilisation measured on M1 in the March post).
They are predictions, not measurements, and the scene says so on screen.
"""

from manim import *

TALKER_GB = 0.503
CP_PASS_GB = 1.289 / 15
FRAME_GB = TALKER_GB + 15 * CP_PASS_GB
PRED = {  # ms per frame at 65–69% of peak bandwidth
    "M1 · 68 GB/s": (38.1, 40.4),
    "M5 Pro · 307 GB/s": (8.5, 9.0),
}


class BytesPerFrame(Scene):
    def construct(self):
        self.camera.background_color = "#0d1117"

        title = Text("One decode frame is a memory read", font_size=30, color=WHITE)
        title.to_edge(UP, buff=0.3)
        tag = Text("PREDICTED · 0.6B, q8", font_size=14, color=GREY_B)
        tag.to_corner(UR, buff=0.3)
        self.play(Write(title), FadeIn(tag))

        # ── Unified memory with the two weight slabs ─────────────────────────
        mem = RoundedRectangle(corner_radius=0.1, width=3.4, height=4.2,
                               stroke_color=GREY_B, stroke_width=1.5)
        mem.move_to([-4.6, -0.35, 0])
        mem_lbl = Text("unified memory", font_size=15, color=GREY_A).next_to(mem, UP, buff=0.12)

        talker = Rectangle(width=2.8, height=1.7, fill_color=BLUE_D, fill_opacity=0.55,
                           stroke_color=BLUE_B, stroke_width=1.5)
        talker.move_to(mem.get_center() + UP * 0.85)
        talker_t = Text(f"Talker\n28 layers · {TALKER_GB:.2f} GB", font_size=14, color=WHITE,
                        line_spacing=0.9).move_to(talker)

        cp = Rectangle(width=2.8, height=0.55, fill_color=ORANGE, fill_opacity=0.5,
                       stroke_color=ORANGE, stroke_width=1.5)
        cp.move_to(mem.get_center() + DOWN * 0.75)
        cp_t = Text(f"code predictor · {CP_PASS_GB * 1000:.0f} MB", font_size=13,
                    color=WHITE).move_to(cp)

        gpu = RoundedRectangle(corner_radius=0.1, width=1.8, height=1.4,
                               fill_color=GREY_E, fill_opacity=0.6, stroke_color=TEAL_B)
        gpu.move_to([-0.7, -0.35, 0])
        gpu_t = Text("GPU", font_size=18, color=TEAL_B).move_to(gpu)

        self.play(Create(mem), FadeIn(mem_lbl), FadeIn(talker), FadeIn(talker_t),
                  FadeIn(cp), FadeIn(cp_t), Create(gpu), FadeIn(gpu_t))

        # running byte counter
        counter_lbl = Text("bytes read this frame", font_size=14, color=GREY_A)
        counter_lbl.move_to([-0.7, 2.0, 0])
        # Text, not DecimalNumber: DecimalNumber needs a LaTeX install.
        gb = ValueTracker(0.0)
        counter = always_redraw(lambda: Text(f"{gb.get_value():.2f} GB", font_size=30,
                                             color=WHITE).next_to(counter_lbl, DOWN, buff=0.15))
        self.play(FadeIn(counter_lbl), FadeIn(counter))

        def stream(src, color, amount, run_time):
            dot = src.copy().set_fill(color, 0.85).set_stroke(width=0)
            self.play(dot.animate.move_to(gpu).scale(0.15).set_opacity(0),
                      gb.animate.set_value(gb.get_value() + amount),
                      run_time=run_time, rate_func=linear)
            self.remove(dot)

        step_lbl = Text("Talker step: read once", font_size=15, color=BLUE_B)
        step_lbl.move_to([-0.7, -1.6, 0])
        self.play(FadeIn(step_lbl))
        stream(talker, BLUE_B, TALKER_GB, 1.0)

        pass_lbl = Text("code predictor: pass 1 / 15", font_size=15, color=ORANGE)
        pass_lbl.move_to(step_lbl)
        self.play(ReplacementTransform(step_lbl, pass_lbl), run_time=0.3)
        for k in range(15):
            new = Text(f"code predictor: pass {k + 1} / 15", font_size=15, color=ORANGE)
            new.move_to(pass_lbl)
            self.remove(pass_lbl)
            self.add(new)
            pass_lbl = new
            stream(cp, ORANGE, CP_PASS_GB, 0.22 if k > 1 else 0.5)

        note = Text("15 small passes read 2.6× more\nthan the Talker", font_size=14,
                    color=GREY_A, line_spacing=0.9).next_to(pass_lbl, DOWN, buff=0.2)
        self.play(FadeIn(note))
        self.wait(0.6)

        # ── Divide by bandwidth: M1 vs M5 Pro ────────────────────────────────
        right_title = Text(f"{FRAME_GB:.2f} GB ÷ bandwidth = time per frame", font_size=16,
                           color=WHITE).move_to([3.9, 2.0, 0])
        self.play(FadeIn(right_title))

        axis_x0, axis_w, max_ms = 1.6, 4.6, 90.0
        base = Line([axis_x0, -1.9, 0], [axis_x0 + axis_w, -1.9, 0], stroke_color=GREY_C)
        budget_x = axis_x0 + axis_w * 80 / max_ms
        budget = DashedLine([budget_x, 1.4, 0], [budget_x, -1.9, 0], stroke_color=GREY_A)
        budget_t = Text("80 ms budget", font_size=12, color=GREY_A).next_to(budget, UP, buff=0.05)
        self.play(Create(base), Create(budget), FadeIn(budget_t))

        for i, ((name, (lo, hi)), color) in enumerate(zip(PRED.items(), [BLUE_C, TEAL_C])):
            y = 0.6 - i * 1.4
            lbl = Text(name, font_size=14, color=GREY_A).move_to([axis_x0, y + 0.42, 0],
                                                                aligned_edge=LEFT)
            bar = Rectangle(width=0.01, height=0.45, fill_color=color, fill_opacity=0.85,
                            stroke_width=0).move_to([axis_x0, y, 0], aligned_edge=LEFT)
            target = Rectangle(width=axis_w * hi / max_ms, height=0.45, fill_color=color,
                               fill_opacity=0.85, stroke_width=0).move_to([axis_x0, y, 0],
                                                                         aligned_edge=LEFT)
            val = Text(f"{lo:.1f}–{hi:.1f} ms", font_size=14, color=WHITE)
            val.next_to(target, RIGHT, buff=0.12)
            self.play(FadeIn(lbl), Transform(bar, target), run_time=0.9)
            self.play(FadeIn(val), run_time=0.3)

        foot = Text("predicted at 65–69% of peak bandwidth · Talker + 15 passes · decode excluded",
                    font_size=12, color=GREY_B).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(foot))
        self.wait(2.0)
