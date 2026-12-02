"""High-Dimensional Information Spheres: Beyond Rigid Matrices Into Many Dimensions.

A 4-act 3Blue1Brown-inspired Manim visualization exploring how information flows
between connected spheres — moving from rigid matrix/MLP patterns to randomized
connections in 3D, zooming fractally outside 3D into neighboring spaces, and
rotating a unified 4D information network through our 3D lens:

  Act I   — Beyond the Matrix: Spheres start in a structured MLP/matrix-style grid
            carrying activation values, then break free into randomized 3D
            connections with weighted signals firing across the web.
  Act II  — Outside Our 3D Space: Zooming out shrinks our 3D network into one
            region while revealing other 3D spaces beside it — with randomized
            cross-dimensional bridges carrying signals between inside & outside.
  Act III — Fractal Zoom: Zooming inside a single activated sphere unfolds an
            inner 3D network whose connections still reach out through its
            boundary to distant spheres in outer spaces.
  Act IV  — Many Dimensions at Once: A 4D network with randomized cross-dimensional
            connections rotates smoothly through 3D, pulling "outside" spheres
            into view while live information pulses fire across all 4 dimensions.

Usage:
    PYTHONPATH=. manim -qm scenes/high_dim_info_spheres.py HighDimInfoSpaces
    PYTHONPATH=. manim -ql scenes/high_dim_info_spheres.py Act1_MatrixToRandom3D
"""

from __future__ import annotations

import numpy as np
from manim import *

from scenes.geometry import (
    bezier_control_points_3d,
    hypergraph_4d,
    matrix_mlp_grid_3d,
    organic_cloud_3d,
    project_4d_to_3d,
    randomized_weighted_edges,
    rotate_4d,
    subspace_cloud_3d,
)

# ---------------------------------------------------------------------------
# Color Palette (3Blue1Brown-Inspired Information & Activation Glows)
# ---------------------------------------------------------------------------
BG_COLOR = "#070B14"
NODE_DIM = ManimColor("#1E3A5F")      # Low activation value (near 0)
NODE_MID = ManimColor("#38BDF8")      # Medium activation value (bright cyan)
NODE_HIGH = ManimColor("#FDE047")     # High activation value (warm luminous gold)
HOT_CORE = ManimColor("#FEF9C3")      # Peak firing flash

EDGE_POS = ManimColor("#38BDF8")      # Positive / excitatory weight (cyan-blue)
EDGE_NEG = ManimColor("#FB7185")      # Negative / inhibitory weight (coral-rose)
EDGE_MATRIX = ManimColor("#60A5FA")   # Structured matrix grid lines
BRIDGE_COLOR = ManimColor("#C084FC")  # Cross-dimensional connection (violet-magenta)
GOLD_PULSE = ManimColor("#FBBF24")    # Primary firing signal pulse
CYAN_PULSE = ManimColor("#67E8F9")    # Secondary firing signal pulse

SPACE_B_NODE = ManimColor("#818CF8")  # Neighboring space B accent (indigo)
SPACE_C_NODE = ManimColor("#F472B6")  # Neighboring space C accent (rose-pink)
SLATE_FRAME = ManimColor("#64748B")
TEXT_PRIMARY = ManimColor("#F1F5F9")


# ---------------------------------------------------------------------------
# Reusable 3D & HUD Builders
# ---------------------------------------------------------------------------
def activation_color(value: float, base_tint: ManimColor = NODE_MID) -> ManimColor:
    """Map an information activation value in [0, 1] to a luminous sphere color."""
    v = float(np.clip(value, 0.0, 1.0))
    if v < 0.55:
        return interpolate_color(NODE_DIM, base_tint, v / 0.55)
    return interpolate_color(base_tint, NODE_HIGH, (v - 0.55) / 0.45)


def make_sphere(
    pos: np.ndarray,
    radius: float = 0.145,
    color: ManimColor = NODE_MID,
    opacity: float = 0.96,
    resolution: tuple[int, int] = (10, 10),
) -> Sphere:
    """Create a smoothly shaded 3D sphere (fast resolution for crisp renders)."""
    s = Sphere(
        center=np.asarray(pos, dtype=float),
        radius=radius,
        resolution=resolution,
        checkerboard_colors=False,
    )
    s.set_color(color)
    s.set_fill(color, opacity=opacity)
    s.set_stroke(width=0)
    return s


def make_weighted_edge(
    p0: np.ndarray,
    p1: np.ndarray,
    weight: float = 0.7,
    opacity_scale: float = 1.0,
) -> Line:
    """Create a 3D edge whose color & thickness reflect its signed information weight."""
    col = EDGE_POS if weight >= 0 else EDGE_NEG
    mag = abs(weight)
    line = Line(np.asarray(p0, dtype=float), np.asarray(p1, dtype=float))
    line.set_stroke(
        color=col,
        width=1.0 + 1.9 * mag,
        opacity=(0.24 + 0.44 * mag) * opacity_scale,
    )
    return line


def make_curved_bridge(
    p0: np.ndarray,
    p1: np.ndarray,
    arch_vec: np.ndarray,
    color: ManimColor = BRIDGE_COLOR,
    stroke_width: float = 2.0,
    opacity: float = 0.62,
) -> CubicBezier:
    """Create a smooth 3D Bezier arc connecting spheres across separate 3D spaces."""
    a, c1, c2, b = bezier_control_points_3d(p0, p1, arch_vec)
    curve = CubicBezier(a, c1, c2, b)
    curve.set_stroke(color=color, width=stroke_width, opacity=opacity)
    return curve


def make_wireframe_box(
    center: np.ndarray,
    side: float = 2.0,
    color: ManimColor = SLATE_FRAME,
    opacity: float = 0.30,
    stroke_width: float = 1.2,
) -> VGroup:
    """Create a translucent 3D wireframe cube bounding a 3D subspace."""
    h = side / 2.0
    cx, cy, cz = center
    corners = [
        np.array([cx + dx, cy + dy, cz + dz])
        for dx in (-h, h)
        for dy in (-h, h)
        for dz in (-h, h)
    ]
    lines = VGroup()
    for i in range(8):
        for j in range(i + 1, 8):
            diff = np.abs(corners[i] - corners[j])
            if np.isclose(np.sum(diff > 1e-6), 1):
                ln = Line(corners[i], corners[j])
                ln.set_stroke(color=color, width=stroke_width, opacity=opacity)
                lines.add(ln)
    return lines


def make_hud_header(
    act_tag: str,
    title_text: str,
    math_tex: str | None = None,
    accent: ManimColor = NODE_MID,
) -> VGroup:
    """Create a clean fixed-in-frame top-left header."""
    tag = Text(act_tag.upper(), font_size=17, weight=BOLD, color=accent)
    title = Text(title_text, font_size=26, weight=MEDIUM, color=TEXT_PRIMARY)
    stack = VGroup(tag, title).arrange(DOWN, aligned_edge=LEFT, buff=0.07)
    if math_tex:
        eq = MathTex(math_tex, font_size=26, color=accent)
        stack.add(eq)
        stack.arrange(DOWN, aligned_edge=LEFT, buff=0.08)
    stack.to_corner(UL, buff=0.38)
    return stack


def make_hud_caption(text: str) -> VGroup:
    """Create a clean bottom-center caption pill."""
    label = Text(text, font_size=21, color=TEXT_PRIMARY)
    bg = RoundedRectangle(
        corner_radius=0.12,
        width=label.width + 0.52,
        height=label.height + 0.26,
        fill_color=BG_COLOR,
        fill_opacity=0.82,
        stroke_color=SLATE_FRAME,
        stroke_width=1.0,
        stroke_opacity=0.45,
    )
    bg.move_to(label.get_center())
    group = VGroup(bg, label)
    group.to_edge(DOWN, buff=0.32)
    return group


# ---------------------------------------------------------------------------
# Base Scene Mixin with Signal Firing & 4 Acts
# ---------------------------------------------------------------------------
class _HighDimInfoBase(ThreeDScene):
    def setup(self) -> None:
        super().setup()
        self.camera.background_color = BG_COLOR
        self._active_hud: list[Mobject] = []

    def swap_hud(
        self,
        header: VGroup | None = None,
        caption: VGroup | None = None,
        run_time: float = 0.55,
    ) -> None:
        """Cleanly replace fixed-in-frame HUD elements without overlapping text."""
        fade_outs = [FadeOut(m, run_time=run_time * 0.65) for m in self._active_hud]
        if fade_outs:
            self.play(*fade_outs)
            for m in self._active_hud:
                self.remove_fixed_in_frame_mobjects(m)
            self._active_hud.clear()

        new_items = [m for m in (header, caption) if m is not None]
        if new_items:
            for m in new_items:
                self.add_fixed_in_frame_mobjects(m)
                self._active_hud.append(m)
            self.play(*[FadeIn(m, run_time=run_time) for m in new_items])

    def fire_wave(
        self,
        firings: list[tuple[VMobject, Sphere | None, ManimColor, ManimColor | None]],
        run_time: float = 0.9,
        spark_radius: float = 0.06,
        pulse_width: float = 5.0,
    ) -> None:
        """Send luminous information pulses along edges & brighten receiving spheres.

        Each entry is (path_mobj, target_sphere, pulse_color, new_target_color_or_None).
        """
        travel_anims: list[Animation] = []
        sparks: list[Dot3D] = []
        arrival_anims: list[Animation] = []
        seen_targets: set[int] = set()

        for path_mobj, target_sphere, pulse_color, new_color in firings:
            glow = path_mobj.copy().set_stroke(
                color=pulse_color, width=pulse_width, opacity=1.0
            )
            travel_anims.append(
                ShowPassingFlash(glow, time_width=0.45, run_time=run_time)
            )
            spark = Dot3D(
                point=path_mobj.get_start(),
                radius=spark_radius,
                color=HOT_CORE,
                resolution=(5, 5),
            )
            sparks.append(spark)
            self.add(spark)
            travel_anims.append(
                MoveAlongPath(spark, path_mobj, rate_func=smooth, run_time=run_time)
            )
            if target_sphere is not None and id(target_sphere) not in seen_targets:
                seen_targets.add(id(target_sphere))
                if new_color is not None:
                    arrival_anims.append(
                        target_sphere.animate.set_color(new_color)
                    )
                else:
                    arrival_anims.append(
                        Indicate(target_sphere, color=HOT_CORE, scale_factor=1.32, run_time=0.48)
                    )

        if arrival_anims:
            self.play(
                AnimationGroup(*travel_anims),
                Succession(
                    Wait(run_time * 0.55),
                    AnimationGroup(*arrival_anims, run_time=0.45),
                ),
            )
        else:
            self.play(*travel_anims)

        if sparks:
            self.remove(*sparks)

    # ------------------------------------------------------------------
    # ACT I: Beyond the Matrix — Structured Grid -> Randomized 3D Web
    # ------------------------------------------------------------------
    def run_act_1(self) -> tuple[VGroup, list[Sphere], np.ndarray]:
        self.set_camera_orientation(phi=72 * DEGREES, theta=-78 * DEGREES)

        header1 = make_hud_header(
            "Act I · Information in 3D",
            "From Rigid Matrices to Randomized Connections",
            r"\mathbf{a}^{(l+1)} = \sigma(W \mathbf{a}^{(l)}) \;\longrightarrow\; G(\mathbb{R}^3)",
            accent=NODE_MID,
        )
        cap1 = make_hud_caption(
            "A matrix passes information in a strict, structured pattern from layer to layer."
        )
        self.swap_hud(header1, cap1, run_time=0.65)

        verts_grid, grid_edge_idx = matrix_mlp_grid_3d(x_sep=1.65, y_span=0.80, z_span=1.05)

        # Left column holds varying initial activations; right column starts dim
        init_acts = [0.92, 0.25, 0.78, 0.15, 0.85, 0.42] + [0.14] * 6
        spheres = [
            make_sphere(verts_grid[i], radius=0.145, color=activation_color(init_acts[i]))
            for i in range(12)
        ]
        grid_edges = [
            Line(verts_grid[i], verts_grid[j]).set_stroke(
                color=EDGE_MATRIX, width=1.15, opacity=0.36
            )
            for i, j in grid_edge_idx
        ]

        sphere_group = VGroup(*spheres)
        grid_edge_group = VGroup(*grid_edges)

        self.play(
            LaggedStart(*[GrowFromCenter(s) for s in spheres], lag_ratio=0.04),
            FadeIn(grid_edge_group, run_time=1.2),
            run_time=1.5,
        )

        # Structured MLP-style wave: active left nodes (0, 2, 4) fire cleanly into right plane
        right_acts = [0.75, 0.30, 0.95, 0.62, 0.22, 0.88]
        matrix_firings = []
        for src in (0, 2, 4):
            for k, dst in enumerate(range(6, 12)):
                if (src + dst) % 2 == 0:
                    matrix_firings.append(
                        (
                            Line(verts_grid[src], verts_grid[dst]),
                            spheres[dst],
                            GOLD_PULSE,
                            activation_color(right_acts[k]),
                        )
                    )
        self.fire_wave(matrix_firings, run_time=0.95)

        # Now BREAK FREE of the rigid matrix into randomized 3D connections!
        cap2 = make_hud_caption(
            "Now break the rigid grid: spheres scatter in 3D with randomized weighted links."
        )
        self.swap_hud(header1, cap2, run_time=0.55)
        self.begin_ambient_camera_rotation(rate=0.15)

        verts_rand = organic_cloud_3d(n=12, radius=1.95, seed=42)
        rand_edge_specs = randomized_weighted_edges(verts_rand, num_edges=24, seed=17)
        rand_edges = [
            make_weighted_edge(verts_rand[i], verts_rand[j], weight=w)
            for i, j, w in rand_edge_specs
        ]
        rand_edge_group = VGroup(*rand_edges)

        self.play(
            FadeOut(grid_edge_group, run_time=0.9),
            *[spheres[i].animate.move_to(verts_rand[i]) for i in range(12)],
            LaggedStart(*[Create(e) for e in rand_edges], lag_ratio=0.025),
            run_time=1.8,
        )

        # Randomized information cascade: signals jump organically across 3D!
        cap3 = make_hud_caption(
            "Neurons fire in any direction — positive & negative weights reshape activations."
        )
        self.swap_hud(header1, cap3, run_time=0.5)

        wave1 = []
        for idx, (i, j, w) in enumerate(rand_edge_specs[:7]):
            p_col = GOLD_PULSE if w >= 0 else EDGE_NEG
            new_act = 0.92 if w >= 0 else 0.18
            wave1.append(
                (Line(verts_rand[i], verts_rand[j]), spheres[j], p_col, activation_color(new_act))
            )
        self.fire_wave(wave1, run_time=0.9)

        wave2 = []
        for i, j, w in rand_edge_specs[7:14]:
            p_col = CYAN_PULSE if w >= 0 else EDGE_NEG
            new_act = 0.85 if w >= 0 else 0.25
            wave2.append(
                (Line(verts_rand[j], verts_rand[i]), spheres[i], p_col, activation_color(new_act))
            )
        self.fire_wave(wave2, run_time=0.9)

        self.stop_ambient_camera_rotation()
        cluster_group = VGroup(sphere_group, rand_edge_group)
        return cluster_group, spheres, verts_rand

    # ------------------------------------------------------------------
    # ACT II: Stepping Outside 3D — Zoom Out to Neighboring Spaces
    # ------------------------------------------------------------------
    def run_act_2(
        self,
        existing_cluster: VGroup | None = None,
        existing_spheres: list[Sphere] | None = None,
        existing_pts: np.ndarray | None = None,
    ) -> tuple[dict[str, VGroup], list[CubicBezier], list[VGroup]]:
        # Align camera cleanly so +X is right, +Z is up, +Y is depth
        self.move_camera(phi=73 * DEGREES, theta=-90 * DEGREES, run_time=0.9)

        header2 = make_hud_header(
            "Act II · Beyond 3D Space",
            "Zooming Out to Neighboring Information Spaces",
            r"\mathbb{R}^3_A \;\oplus\; \mathbb{R}^3_B \;\oplus\; \mathbb{R}^3_C \;\subset\; \mathbb{R}^n",
            accent=BRIDGE_COLOR,
        )
        cap2 = make_hud_caption(
            "Zooming out shrinks our 3D space — revealing more spheres outside on the side."
        )
        self.swap_hud(header2, cap2, run_time=0.6)

        c_a = np.array([-3.65, 0.0, 0.0])
        c_b = np.array([0.0, 0.0, 0.0])
        c_c = np.array([3.65, 0.0, 0.0])

        box_a = make_wireframe_box(c_a, side=2.0, color=NODE_MID, opacity=0.32)
        box_b = make_wireframe_box(c_b, side=2.0, color=SPACE_B_NODE, opacity=0.32)
        box_c = make_wireframe_box(c_c, side=2.0, color=SPACE_C_NODE, opacity=0.32)

        # Faint ghost subspaces further out to convey an unbounded higher-dimensional expanse
        ghost_l = make_wireframe_box(np.array([-6.5, 0.6, 0.1]), side=1.7, color=SLATE_FRAME, opacity=0.14)
        ghost_r = make_wireframe_box(np.array([6.5, 0.6, 0.1]), side=1.7, color=SLATE_FRAME, opacity=0.14)

        # Fast, clean zoom-out of our existing 3D cluster into Space A (left)!
        scale_a = 0.42
        if existing_cluster is not None and existing_spheres is not None and existing_pts is not None:
            pts_a = existing_pts * scale_a + c_a
            self.play(
                existing_cluster.animate.scale(scale_a).move_to(c_a),
                FadeIn(box_a),
                run_time=1.25,
            )
            space_a_group = VGroup(box_a, existing_cluster)
            spheres_a = existing_spheres
        else:
            local_a, edges_a_spec = subspace_cloud_3d(n=9, radius=0.80, seed=11)
            pts_a = local_a + c_a
            spheres_a = [make_sphere(p, radius=0.095, color=activation_color(0.65, NODE_MID)) for p in pts_a]
            edges_a = [make_weighted_edge(pts_a[i], pts_a[j], w, 0.85) for i, j, w in edges_a_spec]
            space_a_group = VGroup(box_a, VGroup(*edges_a), VGroup(*spheres_a))
            self.play(FadeIn(space_a_group, run_time=0.8))

        # Build Space B (center) and Space C (right) with randomized internal connections
        def build_neighbor(
            center: np.ndarray,
            tint: ManimColor,
            box: VGroup,
            seed: int,
        ) -> tuple[VGroup, list[Sphere], np.ndarray]:
            rng = np.random.default_rng(seed)
            local_pts, edge_specs = subspace_cloud_3d(n=9, radius=0.78, seed=seed)
            world_pts = local_pts + center
            s_list = [
                make_sphere(p, radius=0.095, color=activation_color(float(rng.uniform(0.2, 0.8)), tint))
                for p in world_pts
            ]
            e_list = [make_weighted_edge(world_pts[i], world_pts[j], w, 0.85) for i, j, w in edge_specs]
            return VGroup(box, VGroup(*e_list), VGroup(*s_list)), s_list, world_pts

        space_b_group, spheres_b, pts_b = build_neighbor(c_b, SPACE_B_NODE, box_b, seed=29)
        space_c_group, spheres_c, pts_c = build_neighbor(c_c, SPACE_C_NODE, box_c, seed=47)

        self.play(
            FadeIn(ghost_l, run_time=0.8),
            FadeIn(space_b_group, shift=RIGHT * 0.35, run_time=1.0),
            FadeIn(space_c_group, shift=RIGHT * 0.60, run_time=1.1),
            FadeIn(ghost_r, run_time=0.8),
        )

        # Clean fixed-in-frame subspace labels positioned below each 3D box
        lbl_a = Text("Our 3D Space", font_size=19, color=NODE_MID).move_to(np.array([-3.75, -2.02, 0.0]))
        lbl_b = Text("Adjacent Space", font_size=19, color=SPACE_B_NODE).move_to(np.array([0.0, -2.02, 0.0]))
        lbl_c = Text("Distant Space", font_size=19, color=SPACE_C_NODE).move_to(np.array([3.75, -2.02, 0.0]))
        space_labels = VGroup(lbl_a, lbl_b, lbl_c)
        self.add_fixed_in_frame_mobjects(space_labels)
        self.play(FadeIn(space_labels, run_time=0.5))

        # Randomized cross-dimensional connections bridging OUTSIDE our 3D space!
        cap_cross = make_hud_caption(
            "In high dimensions, randomized connections reach straight across separate 3D spaces."
        )
        self.swap_hud(header2, cap_cross, run_time=0.55)

        n_a = len(pts_a)
        ab_pairs = [
            (0 % n_a, 2, np.array([0.0, -0.35, 0.65])),
            (3 % n_a, 5, np.array([0.0, 0.40, 0.35])),
            (5 % n_a, 1, np.array([0.0, -0.25, -0.58])),
            (8 % n_a, 7, np.array([0.0, 0.30, -0.42])),
            (10 % n_a, 4, np.array([0.0, 0.0, 0.22])),
        ]
        bc_pairs = [
            (2, 6, np.array([0.0, -0.30, 0.60])),
            (5, 0, np.array([0.0, 0.38, 0.32])),
            (1, 8, np.array([0.0, -0.25, -0.55])),
            (7, 3, np.array([0.0, 0.30, -0.40])),
            (4, 5, np.array([0.0, 0.0, -0.20])),
        ]
        # Long-range non-local bridges jumping straight from Space A -> Space C!
        ac_pairs = [
            (1 % n_a, 2, np.array([0.0, -0.20, 1.65])),
            (7 % n_a, 4, np.array([0.0, 0.25, -1.55])),
        ]

        bridges_ab = [
            make_curved_bridge(pts_a[i], pts_b[j], arch, color=BRIDGE_COLOR, stroke_width=2.0, opacity=0.60)
            for i, j, arch in ab_pairs
        ]
        bridges_bc = [
            make_curved_bridge(pts_b[i], pts_c[j], arch, color=BRIDGE_COLOR, stroke_width=2.0, opacity=0.60)
            for i, j, arch in bc_pairs
        ]
        bridges_ac = [
            make_curved_bridge(pts_a[i], pts_c[j], arch, color=GOLD_PULSE, stroke_width=2.3, opacity=0.58)
            for i, j, arch in ac_pairs
        ]

        all_bridges = bridges_ab + bridges_bc + bridges_ac
        self.play(
            LaggedStart(*[Create(b) for b in bridges_ab], lag_ratio=0.08),
            LaggedStart(*[Create(b) for b in bridges_bc], lag_ratio=0.08),
            run_time=1.2,
        )
        self.play(LaggedStart(*[Create(b) for b in bridges_ac], lag_ratio=0.14), run_time=0.9)

        # Gentle 3D camera shift while firing information across spaces!
        cap_fire = make_hud_caption(
            "Information pulses fire out of our 3D space — lighting up spheres far outside it."
        )
        self.swap_hud(header2, cap_fire, run_time=0.5)
        self.move_camera(phi=68 * DEGREES, theta=-81 * DEGREES, run_time=0.8)

        wave_ab = [
            (bridges_ab[k], spheres_b[ab_pairs[k][1]], GOLD_PULSE, activation_color(0.92, SPACE_B_NODE))
            for k in range(len(bridges_ab))
        ]
        self.fire_wave(wave_ab, run_time=0.95)

        wave_bc_ac = [
            (bridges_bc[k], spheres_c[bc_pairs[k][1]], CYAN_PULSE, activation_color(0.90, SPACE_C_NODE))
            for k in range(len(bridges_bc))
        ] + [
            (bridges_ac[k], spheres_c[ac_pairs[k][1]], GOLD_PULSE, NODE_HIGH)
            for k in range(len(bridges_ac))
        ]
        self.fire_wave(wave_bc_ac, run_time=1.0)

        self.move_camera(phi=73 * DEGREES, theta=-90 * DEGREES, run_time=0.7)

        cells = {
            "A": space_a_group,
            "B": space_b_group,
            "C": space_c_group,
            "ghosts": VGroup(ghost_l, ghost_r),
        }
        return cells, all_bridges, [space_labels]

    # ------------------------------------------------------------------
    # ACT III: Fractal Zoom-In — Every Sphere Unfolds Into Another 3D Space
    # ------------------------------------------------------------------
    def run_act_3(
        self,
        prev_cells: dict[str, VGroup] | None = None,
        prev_bridges: list[CubicBezier] | None = None,
        prev_fixed: list[VGroup] | None = None,
    ) -> VGroup:
        header3 = make_hud_header(
            "Act III · Fractal Zoom",
            "Inside Any Sphere Lies Another Connected Space",
            r"\mathbb{R}^3 \;\subset\; \mathbb{R}^6 \;\subset\; \cdots \;\subset\; \mathbb{R}^n",
            accent=GOLD_PULSE,
        )
        cap3 = make_hud_caption(
            "Zooming fractally into one sphere reveals a whole randomized 3D network inside it."
        )
        self.swap_hud(header3, cap3, run_time=0.55)

        fade_fixed: list[Animation] = []
        if prev_fixed:
            for fm in prev_fixed:
                fade_fixed.append(FadeOut(fm, run_time=0.45))
                self.remove_fixed_in_frame_mobjects(fm)

        outer_prev = VGroup()
        if prev_cells:
            for v in prev_cells.values():
                outer_prev.add(v)
        if prev_bridges:
            outer_prev.add(*prev_bridges)

        # Translucent geodesic rings marking the boundary of the magnified sphere
        shell_rings = VGroup()
        for ang, axis in (
            (0.0, RIGHT),
            (PI / 2, RIGHT),
            (PI / 2, UP),
            (PI / 4, RIGHT + UP),
        ):
            ring = Circle(radius=2.0)
            ring.set_stroke(color=SPACE_B_NODE, width=1.5, opacity=0.30)
            if ang != 0.0:
                ring.rotate(ang, axis=axis)
            shell_rings.add(ring)

        # Nested randomized 3D constellation inside the zoomed sphere
        inner_pts, inner_edge_specs = subspace_cloud_3d(n=9, radius=1.22, seed=73)
        inner_spheres = [
            make_sphere(
                inner_pts[i],
                radius=0.115,
                color=activation_color(0.75 if i % 2 == 0 else 0.35, NODE_MID),
            )
            for i in range(len(inner_pts))
        ]
        inner_edges = [
            make_weighted_edge(inner_pts[i], inner_pts[j], w)
            for i, j, w in inner_edge_specs
        ]

        # External filaments reaching OUT through the sphere boundary to distant outer spheres!
        # Positioned in clean open space well clear of the top header and bottom caption.
        outer_anchors = [
            np.array([-5.1, 0.4, 1.30]),
            np.array([-4.9, -0.5, -1.25]),
            np.array([5.1, 0.5, 1.30]),
            np.array([4.9, -0.5, -1.25]),
            np.array([2.85, -0.6, 2.15]),
            np.array([-2.85, 0.6, -2.05]),
        ]
        anchor_spheres = [
            make_sphere(p, radius=0.135, color=SPACE_C_NODE if p[0] > 0 else NODE_MID, opacity=0.88)
            for p in outer_anchors
        ]
        filament_specs = [
            (0, 0, np.array([0.0, 0.25, 0.55])),
            (2, 1, np.array([0.0, -0.25, -0.55])),
            (5, 2, np.array([0.0, 0.28, 0.55])),
            (7, 3, np.array([0.0, -0.28, -0.55])),
            (4, 4, np.array([0.30, -0.20, 0.25])),
            (6, 5, np.array([-0.30, 0.20, -0.25])),
        ]
        filaments = [
            make_curved_bridge(
                inner_pts[src_i],
                outer_anchors[anc_i],
                arch,
                color=BRIDGE_COLOR,
                stroke_width=2.1,
                opacity=0.66,
            )
            for src_i, anc_i, arch in filament_specs
        ]

        fractal_group = VGroup(
            shell_rings,
            VGroup(*inner_edges),
            VGroup(*inner_spheres),
            VGroup(*filaments),
            VGroup(*anchor_spheres),
        )

        # Fractal zoom-in transition
        if len(outer_prev) > 0:
            self.play(
                *fade_fixed,
                outer_prev.animate.scale(2.6).set_opacity(0.0),
                FadeIn(shell_rings, scale=0.25),
                LaggedStart(*[GrowFromCenter(s) for s in inner_spheres], lag_ratio=0.05),
                LaggedStart(*[Create(e) for e in inner_edges], lag_ratio=0.025),
                run_time=1.45,
            )
            self.remove(outer_prev)
        else:
            self.set_camera_orientation(phi=70 * DEGREES, theta=-85 * DEGREES)
            self.play(
                FadeIn(shell_rings, scale=0.3),
                LaggedStart(*[GrowFromCenter(s) for s in inner_spheres], lag_ratio=0.05),
                LaggedStart(*[Create(e) for e in inner_edges], lag_ratio=0.025),
                run_time=1.3,
            )

        self.begin_ambient_camera_rotation(rate=0.16)

        self.play(
            LaggedStart(*[Create(f) for f in filaments], lag_ratio=0.07),
            LaggedStart(*[GrowFromCenter(a) for a in anchor_spheres], lag_ratio=0.07),
            run_time=1.2,
        )

        cap_out = make_hud_caption(
            "Internal signals fire randomly, then shoot outward through the boundary to outer spaces."
        )
        self.swap_hud(header3, cap_out, run_time=0.5)

        internal_firings = [
            (
                Line(inner_pts[i], inner_pts[j]),
                inner_spheres[j],
                GOLD_PULSE if w >= 0 else EDGE_NEG,
                activation_color(0.95 if w >= 0 else 0.25, NODE_MID),
            )
            for i, j, w in inner_edge_specs[:5]
        ]
        self.fire_wave(internal_firings, run_time=0.8)

        outward_firings = [
            (filaments[k], anchor_spheres[filament_specs[k][1]], GOLD_PULSE, NODE_HIGH)
            for k in range(len(filaments))
        ]
        self.fire_wave(outward_firings, run_time=0.95)

        self.stop_ambient_camera_rotation()
        return fractal_group

    # ------------------------------------------------------------------
    # ACT IV: Unified 4D Projection — Rotating Randomized 4D Network
    # ------------------------------------------------------------------
    def run_act_4(self, prev_group: VGroup | None = None) -> None:
        self.move_camera(phi=68 * DEGREES, theta=-55 * DEGREES, run_time=0.85)

        header4 = make_hud_header(
            "Act IV · Many Dimensions at Once",
            "4D Information Network Rotating Through 3D",
            r"\mathbb{R}^4 \;\xrightarrow{\;\text{project}\;}\; \mathbb{R}^3",
            accent=NODE_MID,
        )
        cap4 = make_hud_caption(
            "In 4D, 'outside' spheres aren't separated — rotating brings them straight into our 3D view."
        )
        self.swap_hud(header4, cap4, run_time=0.55)

        if prev_group is not None:
            self.play(FadeOut(prev_group, scale=0.45, run_time=0.85))

        verts_4d, scaffold_edges, random_4d_edges = hypergraph_4d(seed=99)
        t_tracker = ValueTracker(0.0)

        # Live randomized 4D signal paths gliding along moving 4D edges
        signal_specs: list[tuple[int, int, float, float, ManimColor]] = [
            (random_4d_edges[0][0], random_4d_edges[0][1], 0.00, 1.30, GOLD_PULSE),
            (random_4d_edges[2][0], random_4d_edges[2][1], 0.20, 1.20, CYAN_PULSE),
            (random_4d_edges[4][0], random_4d_edges[4][1], 0.42, 1.15, GOLD_PULSE),
            (random_4d_edges[6][0], random_4d_edges[6][1], 0.65, 1.25, BRIDGE_COLOR),
            (random_4d_edges[8][0], random_4d_edges[8][1], 0.12, 1.35, EDGE_NEG),
            (random_4d_edges[10][0], random_4d_edges[10][1], 0.52, 1.20, GOLD_PULSE),
            (random_4d_edges[12][0], random_4d_edges[12][1], 0.78, 1.15, CYAN_PULSE),
            (random_4d_edges[14][0], random_4d_edges[14][1], 0.33, 1.30, GOLD_PULSE),
        ]

        # Pre-allocate 3D mobjects once and update them in place each frame for fast 4D rendering
        rot0 = rotate_4d(verts_4d)
        pts0, w0 = project_4d_to_3d(rot0, viewer_w=3.25, scale=2.70)

        scaffold_lines = [
            Line(pts0[i], pts0[j]).set_stroke(color=SLATE_FRAME, width=0.85, opacity=0.16)
            for i, j in scaffold_edges
        ]
        rand_lines = [
            Line(pts0[i], pts0[j]).set_stroke(
                color=EDGE_POS if w >= 0 else EDGE_NEG,
                width=1.4 + 1.5 * abs(w),
                opacity=0.55,
            )
            for i, j, w in random_4d_edges
        ]
        streak_lines = [
            Line(pts0[u], pts0[u] + RIGHT * 0.01).set_stroke(color=sig_col, width=4.8, opacity=0.95)
            for u, _, _, _, sig_col in signal_specs
        ]
        spark_dots = [
            Dot3D(point=pts0[u], radius=0.055, color=HOT_CORE, resolution=(5, 5))
            for u, _, _, _, _ in signal_specs
        ]
        base_rads = np.full(len(pts0), 0.12, dtype=float)
        cur_rads = base_rads.copy()
        node_spheres = [
            make_sphere(pts0[idx], radius=float(base_rads[idx]), color=NODE_MID, resolution=(8, 8))
            for idx in range(len(pts0))
        ]

        hypergraph = VGroup(
            *scaffold_lines,
            *rand_lines,
            *streak_lines,
            *spark_dots,
            *node_spheres,
        )

        def update_4d_frame(_mob: Mobject) -> None:
            t = t_tracker.get_value()
            rot = rotate_4d(
                verts_4d,
                angle_xw=t * 0.92,
                angle_yw=t * 0.52,
                angle_xz=t * 0.28,
            )
            pts_3d, w_vals = project_4d_to_3d(rot, viewer_w=3.25, scale=2.70)

            for ln, (i, j) in zip(scaffold_lines, scaffold_edges):
                ln.put_start_and_end_on(pts_3d[i], pts_3d[j])

            for ln, (i, j, w) in zip(rand_lines, random_4d_edges):
                w_avg = 0.5 * (w_vals[i] + w_vals[j])
                depth = float(np.clip((w_avg + 1.4) / 2.8, 0.0, 1.0))
                base_col = EDGE_POS if w >= 0 else EDGE_NEG
                col = interpolate_color(BRIDGE_COLOR, base_col, depth)
                ln.put_start_and_end_on(pts_3d[i], pts_3d[j])
                ln.set_stroke(color=col, opacity=0.35 + 0.42 * depth)

            activated_boost: dict[int, float] = {}
            for k, (u, v, phase, speed, sig_col) in enumerate(signal_specs):
                frac = (t * speed + phase) % 1.0
                tail = max(0.0, frac - 0.24)
                p_start = pts_3d[u] * (1.0 - tail) + pts_3d[v] * tail
                p_head = pts_3d[u] * (1.0 - frac) + pts_3d[v] * frac
                if np.linalg.norm(p_head - p_start) > 1e-4:
                    streak_lines[k].put_start_and_end_on(p_start, p_head)
                    streak_lines[k].set_stroke(color=sig_col, opacity=0.95)
                else:
                    streak_lines[k].set_stroke(opacity=0.0)
                spark_dots[k].move_to(p_head)
                if frac > 0.84:
                    activated_boost[v] = max(activated_boost.get(v, 0.0), (frac - 0.84) / 0.16)

            for idx, sph in enumerate(node_spheres):
                depth = float(np.clip((w_vals[idx] + 1.4) / 2.8, 0.0, 1.0))
                base_col = interpolate_color(BRIDGE_COLOR, NODE_MID, depth)
                boost = activated_boost.get(idx, 0.0)
                final_col = interpolate_color(base_col, HOT_CORE, boost * 0.90)
                target_rad = (0.085 + 0.068 * depth) * (1.0 + 0.28 * boost)
                ratio = target_rad / cur_rads[idx]
                if abs(ratio - 1.0) > 1e-3:
                    sph.scale(ratio)
                    cur_rads[idx] = target_rad
                sph.move_to(pts_3d[idx])
                sph.set_color(final_col)

        update_4d_frame(hypergraph)
        self.play(FadeIn(hypergraph, run_time=0.9))
        hypergraph.add_updater(update_4d_frame)

        self.play(t_tracker.animate.set_value(2.2), run_time=4.4, rate_func=linear)

        cap_final = make_hud_caption(
            "Higher dimensions aren't walled off — they're extra directions where information connects."
        )
        self.swap_hud(header4, cap_final, run_time=0.55)

        self.play(t_tracker.animate.set_value(4.2), run_time=4.0, rate_func=linear)
        hypergraph.remove_updater(update_4d_frame)
        self.wait(0.7)


# ---------------------------------------------------------------------------
# Full Seamless 4-Act Scene & Standalone Single-Act Scenes
# ---------------------------------------------------------------------------
class HighDimInfoSpaces(_HighDimInfoBase):
    """Complete 4-act visualization of information spheres across 3D, fractal spaces, and 4D."""

    def construct(self) -> None:
        cluster_group, spheres, verts_rand = self.run_act_1()
        cells, bridges, fixed_labels = self.run_act_2(
            existing_cluster=cluster_group,
            existing_spheres=spheres,
            existing_pts=verts_rand,
        )
        fractal_group = self.run_act_3(
            prev_cells=cells,
            prev_bridges=bridges,
            prev_fixed=fixed_labels,
        )
        self.run_act_4(prev_group=fractal_group)


class Act1_MatrixToRandom3D(_HighDimInfoBase):
    """Standalone Act I: Structured matrix/MLP pattern breaking into randomized 3D connections."""

    def construct(self) -> None:
        self.run_act_1()
        self.wait(0.4)


class Act2_Outside3DSpaces(_HighDimInfoBase):
    """Standalone Act II: Zooming out to neighboring 3D spaces with cross-space bridges."""

    def construct(self) -> None:
        self.run_act_2()
        self.wait(0.4)


class Act3_FractalSphereZoom(_HighDimInfoBase):
    """Standalone Act III: Fractal zoom inside a sphere revealing a nested 3D web."""

    def construct(self) -> None:
        self.run_act_3()
        self.wait(0.4)


class Act4_FourDInformationRotation(_HighDimInfoBase):
    """Standalone Act IV: Rotating a randomized 4D information network through 3D."""

    def construct(self) -> None:
        self.run_act_4()
