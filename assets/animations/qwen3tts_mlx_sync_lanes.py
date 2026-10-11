"""
Animation (F5, SCHEMATIC): where the GPU waits.

Two lanes, CPU and GPU, over four decode frames. Before: the CPU builds the
lazy graph for a frame, the GPU runs it, then the per-frame sync
(`mx.eval(...)` + `is_eos.item()`) makes the CPU wait for the GPU before it can
start building the next frame, so each lane idles while the other works.

After: `mx.async_eval` lets the CPU build frame t+1 while the GPU runs frame t
(the EOS check moves one frame behind), and `mx.compile` shrinks the
graph-build bar itself. Widths are illustrative, not measured; the scene is
labelled SCHEMATIC. Swap in real widths only if built from a Metal trace.
"""

from manim import *

X0, UNIT = -5.0, 0.42   # lane start, scene units per "ms" of illustrative time


def bar(t0, dur, y, color, label=None):
    r = Rectangle(width=dur * UNIT, height=0.5, fill_color=color, fill_opacity=0.8,
                  stroke_color="#0d1117", stroke_width=2)
    r.move_to([X0 + t0 * UNIT, y, 0], aligned_edge=LEFT)
    g = VGroup(r)
    if label and dur * UNIT > 0.8:
        g.add(Text(label, font_size=11, color="#0d1117").move_to(r))
    return g


def timeline(build, run, overlap, y_cpu, y_gpu, frames=4):
    """Return (cpu bars, gpu bars, total time) for a simple schedule."""
    cpu, gpu, t_cpu, t_gpu = VGroup(), VGroup(), 0.0, 0.0
    for f in range(frames):
        start_build = t_cpu if overlap else max(t_cpu, t_gpu)
        cpu.add(bar(start_build, build, y_cpu, BLUE_C, f"build {f + 1}"))
        t_cpu = start_build + build
        start_run = max(t_cpu, t_gpu)
        gpu.add(bar(start_run, run, y_gpu, TEAL_C, f"run {f + 1}"))
        t_gpu = start_run + run
    return cpu, gpu, t_gpu


class SyncLanes(Scene):
    def construct(self):
        self.camera.background_color = "#0d1117"

        title = Text("Where the GPU waits", font_size=30, color=WHITE).to_edge(UP, buff=0.3)
        tag = Text("SCHEMATIC", font_size=14, color=GREY_B).to_corner(UR, buff=0.3)
        self.play(Write(title), FadeIn(tag))

        def lanes(y_top, caption):
            cap = Text(caption, font_size=15, color=GREY_A)
            cap.move_to([X0, y_top + 0.55, 0], aligned_edge=LEFT)
            c = Text("CPU", font_size=13, color=BLUE_B).move_to([X0 - 0.55, y_top, 0])
            g = Text("GPU", font_size=13, color=TEAL_B).move_to([X0 - 0.55, y_top - 0.7, 0])
            return VGroup(cap, c, g)

        # Before: serialised by the per-frame sync
        top = 1.6
        hdr1 = lanes(top, "before: mx.eval + .item() every frame → lanes take turns")
        self.play(FadeIn(hdr1))
        cpu1, gpu1, t1 = timeline(build=2.6, run=3.2, overlap=False, y_cpu=top, y_gpu=top - 0.7)
        for c, g in zip(cpu1, gpu1):
            self.play(FadeIn(c), run_time=0.3)
            self.play(FadeIn(g), run_time=0.3)
        idle = Text("GPU idle while CPU builds", font_size=12, color=RED_B)
        idle.next_to(gpu1[1], DOWN, buff=0.12).shift(LEFT * 1.0)
        self.play(FadeIn(idle))

        # After: async_eval overlaps build(t+1) with run(t); compile shrinks build
        top2 = -1.2
        hdr2 = lanes(top2, "after: async_eval overlaps frames · mx.compile shrinks the build")
        self.play(FadeIn(hdr2))
        cpu2, gpu2, t2 = timeline(build=1.2, run=3.2, overlap=True, y_cpu=top2, y_gpu=top2 - 0.7)
        for c, g in zip(cpu2, gpu2):
            self.play(FadeIn(c), FadeIn(g), run_time=0.35)

        for t, y in [(t1, top - 0.7), (t2, top2 - 0.7)]:
            mark = DashedLine([X0 + t * UNIT, y + 1.05, 0], [X0 + t * UNIT, y - 0.35, 0],
                              stroke_color=GREY_B)
            self.play(Create(mark), run_time=0.3)

        foot = Text("bar widths illustrative — the measured version needs a Metal capture",
                    font_size=12, color=GREY_B).to_edge(DOWN, buff=0.25)
        self.play(FadeIn(foot))
        self.wait(2.0)
