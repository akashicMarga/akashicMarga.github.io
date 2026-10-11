"""
Animation (F6, SCHEMATIC): streaming chunks with left context.

A row of 12.5 Hz codec frames. The decoder emits audio in chunks; each chunk is
decoded together with a few frames of left context it does not emit, so the
causal decoder's receptive field is warm at the boundary and no seam appears.

Panel 1: a small first chunk (4 frames = 320 ms, the paper's packet size) gives
an early first packet; a large first chunk (mlx-audio's default
streaming_interval=2.0 s → 25 frames) delays it.
Panel 2: the transfer chunk (what is shipped) is separate from the decode
window (what the decoder sees) — vLLM-Omni's 300-frame window + 25 frames of
left context. Decoding with zero context is where the seam comes from.
Frame counts are scaled down to fit; the scene is labelled SCHEMATIC.
"""

from manim import *

CELL, GAP = 0.3, 0.04
X0 = -6.1


def frames(n, y, color=GREY_D):
    row = VGroup()
    for i in range(n):
        sq = Square(side_length=CELL, fill_color=color, fill_opacity=0.5,
                    stroke_color=GREY_B, stroke_width=0.8)
        sq.move_to([X0 + i * (CELL + GAP) + CELL / 2, y, 0])
        row.add(sq)
    return row


def span(row, i0, i1, color, label, above=True):
    left = row[i0].get_left()[0]
    right = row[i1 - 1].get_right()[0]
    y = row[0].get_center()[1]
    box = Rectangle(width=right - left + 0.06, height=CELL + 0.16, stroke_color=color,
                    stroke_width=2).move_to([(left + right) / 2, y, 0])
    t = Text(label, font_size=12, color=color)
    t.next_to(box, UP if above else DOWN, buff=0.08, aligned_edge=LEFT)
    return VGroup(box, t)


class StreamingChunks(Scene):
    def construct(self):
        self.camera.background_color = "#0d1117"
        title = Text("Streaming: first-chunk size and left context", font_size=28,
                     color=WHITE).to_edge(UP, buff=0.3)
        tag = Text("SCHEMATIC", font_size=14, color=GREY_B).to_corner(UR, buff=0.3)
        self.play(Write(title), FadeIn(tag))

        # ── Panel 1: first-chunk size vs first-packet latency ───────────────
        p1 = Text("first chunk size → time to first audio packet", font_size=16, color=GREY_A)
        p1.move_to([X0, 2.45, 0], aligned_edge=LEFT)
        self.play(FadeIn(p1))

        small = frames(32, 1.55)
        large = frames(32, 0.45)
        self.play(FadeIn(small), FadeIn(large))
        a = span(small, 0, 4, TEAL_B, "4 frames = 320 ms → packet early")
        b = span(large, 0, 25, ORANGE, "25 frames (streaming_interval = 2.0 s) → packet late")
        self.play(Create(a))
        self.play(Create(b))
        for row, n, color in [(small, 4, TEAL_C), (large, 25, ORANGE)]:
            self.play(*[row[i].animate.set_fill(color, 0.85) for i in range(n)], run_time=0.6)
        self.wait(0.5)

        # ── Panel 2: decode window = left context + new frames ───────────────
        p2 = Text("each chunk is decoded with left context it does not emit",
                  font_size=16, color=GREY_A)
        p2.move_to([X0, -0.55, 0], aligned_edge=LEFT)
        self.play(FadeIn(p2))

        row = frames(32, -1.5)
        self.play(FadeIn(row))
        ship_1 = span(row, 0, 12, TEAL_B, "chunk 1 (shipped)")
        self.play(Create(ship_1))
        ctx = span(row, 9, 12, PURPLE_B, "left ctx", above=False)
        ship_2 = span(row, 12, 24, BLUE_B, "chunk 2 (shipped)")
        self.play(Create(ctx), Create(ship_2))
        self.play(*[row[i].animate.set_fill(PURPLE_C, 0.8) for i in range(9, 12)],
                  *[row[i].animate.set_fill(BLUE_C, 0.8) for i in range(12, 24)], run_time=0.6)

        seam = Text("no context → decoder starts cold → audible seam at the boundary",
                    font_size=13, color=RED_B)
        seam.move_to([X0, -2.55, 0], aligned_edge=LEFT)
        ok = Text("vLLM-Omni: 300-frame decode window + 25 frames left context, "
                  "independent of transfer chunk", font_size=12, color=GREY_B)
        ok.next_to(seam, DOWN, buff=0.15, aligned_edge=LEFT)
        self.play(FadeIn(seam))
        self.play(FadeIn(ok))
        self.wait(2.0)
