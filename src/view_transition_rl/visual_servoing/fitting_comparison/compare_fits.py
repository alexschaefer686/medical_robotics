"""Compare fitting approaches that turn noisy vessel-surface points into an image plane.

A synthetic vessel (known centreline, constant radius) lies below the skin in the
phantom frame: skin = the plane z = 0, up = +z pointing into the tissue, all in mm.
Points are sampled uniformly at random on its surface (uniform in arc length and
angle), with Gaussian noise and optional outliers, but only where the surface lies in
two diagonally opposite quadrants of the skin plane seen from above (--quadrants;
quadrants of the phantom x and y axes through the vessel's middle point, which is the
skin-plane origin in all scenarios). Every registered method gets
only these points and returns an image plane (plane_fit.ImagePlane), optionally
with the centreline it estimated on the way.

The reference ("true") plane is fit_image_plane() applied to the true centreline
with the same settings (roll weight, up). So a perfect method's error is 0, and the
remaining distance between the true centreline and the true plane is the error that
comes from the plane model, not from fitting the points.

Interactive 3D view (PyVista): one subplot per method, cameras linked, depth (z, into
the tissue) pointing down. Each shows the true vessel (grey), the sampled points, the
true centreline and plane (black, plane as outline) and the estimate (blue), with the
errors for the points shown. Keys:
  space  new random points          n  next scenario        y  stretch y x4 (sideways errors)
  g  vessel surface    h  points    l  truth    o  estimate    k  skin (z = 0)
  mouse: rotate (left), pan (shift + left / middle), zoom (wheel / right); q closes

The terminal gets statistics per scenario, as mean +- std over --trials random point sets:
  angle      angle between estimated and true plane normals, deg
  roll err   |estimated roll - true roll|, deg
  dist       RMS distance of the TRUE centreline to the ESTIMATED plane, mm
             (how far the real vessel is from the image; the true plane's value is
             the lower bound, printed in the header)
  radius err |estimated radius - true radius|, mm (methods that estimate one)
  time       fit time, ms
  fails      trials in which the method returned no plane
A nearly straight centreline lies in many planes about equally well, so the roll weight
decides between them and "angle" can be large while "dist" is fine.

Adding a method: write  f(points, settings) -> Estimate | None  and decorate it with
@method("name"). Methods that estimate a centreline can turn it into a plane with
plane_from_curve(curve, settings), so they share the reference's plane model; others
may build an ImagePlane any way they like (e.g. fit_image_plane on something else).

python compare_fits.py                          arc scenario first (n cycles through the others)
python compare_fits.py --noise 1.0 --outliers 0.05 --points 400
python compare_fits.py --quadrants all          sample the whole surface (24: quadrants II and IV)
python compare_fits.py --scenario all --no-view statistics for every scenario, no window
python compare_fits.py --screenshot view.png    render off screen to a picture instead
"""

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from view_transition_rl.visual_servoing.cylinder_fit import fit_bent_cylinder
from view_transition_rl.visual_servoing.plane_fit import ImagePlane, fit_image_plane

UP = np.array([0.0, 0.0, 1.0])  # skin normal into the tissue, phantom frame

# Colours: reference palette slot 1 (blue) for the estimate, ink for the truth, greys for context.
ESTIMATE = "#2a78d6"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#8c8c8c"


# --------------------------------------------------------------------------- ground truth

@dataclass
class Vessel:
    name: str
    centre: Callable[[np.ndarray], np.ndarray]  # s (n,) -> (n, 3) centreline points, mm
    s_range: tuple = (-40.0, 40.0)               # parameter range; roughly mm along x
    radius: float = 3.0                          # mm

    def centreline(self, n=200):
        return self.centre(np.linspace(*self.s_range, n))

    def tangent(self, s, h=1e-3):
        d = self.centre(s + h) - self.centre(s - h)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def frame(self, s):
        """Unit tangent t and two unit normals n1 (horizontal), n2 at each s; each (n, 3)."""
        t = self.tangent(s)
        n1 = np.cross(t, UP)
        n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
        return t, n1, np.cross(t, n1)

    def surface(self, n_s=80, n_phi=32):
        """Tube mesh (X, Y, Z), each (n_s, n_phi)."""
        s = np.linspace(*self.s_range, n_s)
        phi = np.linspace(0, 2 * np.pi, n_phi)
        _, n1, n2 = self.frame(s)
        ring = np.cos(phi)[None, :, None] * n1[:, None] + np.sin(phi)[None, :, None] * n2[:, None]
        mesh = self.centre(s)[:, None] + self.radius * ring
        return mesh[..., 0], mesh[..., 1], mesh[..., 2]


def _curve(x, y, z):
    return lambda s: np.column_stack([x(s), y(s), z(s)])


# Sideways (horizontal) bends are kept small: a vessel that bends sideways by much more than
# sqrt(roll_weight) mm (RMS) is closest to a plane parallel to the skin, which no probe can
# image, so there is no true plane (fit_image_plane returns None). Bends in depth are fine.
SCENARIOS = {
    "straight": Vessel("straight, tilted", _curve(lambda s: s, lambda s: 0.3 * s, lambda s: 18 + 0.1 * s)),
    "arc": Vessel("sideways arc", _curve(lambda s: s, lambda s: 0.0015 * s ** 2, lambda s: 18 + 0.05 * s)),
    "s_bend": Vessel("S-bend", _curve(lambda s: s, lambda s: 1.5 * np.sin(s / 12), lambda s: 20 + 0.05 * s)),
    "dive": Vessel("bend in depth", _curve(lambda s: s, lambda s: 0.1 * s, lambda s: 15 + 0.006 * s ** 2)),
}


QUADRANTS = {"13": "quadrants I + III", "24": "quadrants II + IV", "all": "whole surface"}


def quadrant_centre(vessel):
    """Skin-plane (x, y) point the quadrants are taken around: the vessel's middle point."""
    return vessel.centre(np.array([np.mean(vessel.s_range)]))[0, :2]


def in_quadrants(points, centre_xy, quadrants):
    """Mask of (n, 3) points whose (x, y) lies in the chosen quadrants around centre_xy, seen
    from above: "13" = I + III (x and y both above or both below the centre), "24" = II + IV."""
    if quadrants == "all":
        return np.ones(len(points), dtype=bool)
    product = (points[:, 0] - centre_xy[0]) * (points[:, 1] - centre_xy[1])
    return product > 0 if quadrants == "13" else product < 0


def _draw_kept(draw, keep, n, max_batches=200):
    """n samples of draw(m) -> (m, 3) for which keep is True (rejection sampling)."""
    kept, count = [], 0
    for _ in range(max_batches):
        batch = draw(2 * n)
        batch = batch[keep(batch)]
        kept.append(batch)
        count += len(batch)
        if count >= n:
            return np.vstack(kept)[:n]
    raise ValueError("almost no vessel surface lies in the chosen quadrants; try another --quadrants")


def sample_surface(vessel, n, noise_mm, outlier_fraction, rng, quadrants="13"):
    """(n, 3) points: uniform on the part of the tube surface in the chosen skin-plane quadrants
    (see in_quadrants) + N(0, noise_mm^2) per axis; a fraction replaced by outliers uniform in
    the points' bounding box (grown by 3 radii), also only in those quadrants."""
    centre_xy = quadrant_centre(vessel)
    s_dense = np.linspace(*vessel.s_range, 2000)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(vessel.centre(s_dense), axis=0), axis=1))])

    def surface(m):
        s = np.interp(rng.uniform(0, arc[-1], m), arc, s_dense)
        phi = rng.uniform(0, 2 * np.pi, m)
        _, n1, n2 = vessel.frame(s)
        return vessel.centre(s) + vessel.radius * (np.cos(phi)[:, None] * n1 + np.sin(phi)[:, None] * n2)

    def keep(batch):
        return in_quadrants(batch, centre_xy, quadrants)

    points = _draw_kept(surface, keep, n)  # quadrants decided on the surface, before the noise
    points += noise_mm * rng.standard_normal(points.shape)
    n_out = int(round(outlier_fraction * n))
    if n_out:
        lo, hi = points.min(axis=0) - 3 * vessel.radius, points.max(axis=0) + 3 * vessel.radius
        points[rng.choice(n, n_out, replace=False)] = _draw_kept(lambda m: rng.uniform(lo, hi, (m, 3)), keep, n_out)
    return points


# --------------------------------------------------------------------------- methods

@dataclass
class PlaneSettings:
    roll_weight: float = 1.0  # mm^2, see plane_fit
    up: tuple = tuple(UP)     # skin normal into the tissue


@dataclass
class Estimate:
    plane: ImagePlane
    curve: np.ndarray = None   # (m, 3) estimated centreline, if the method has one (shown in the view)
    radius: float = None       # estimated vessel radius, mm, if the method has one


def plane_from_curve(curve, settings):
    """The shared plane model: the image plane closest to a centreline (also used for the truth)."""
    return fit_image_plane(curve, settings.roll_weight, yaw_hint=0.0, up=settings.up)


METHODS = {}


def method(name):
    """Register f(points, settings) -> Estimate | None under name (view / table order = definition order)."""
    def register(fn):
        METHODS[name] = fn
        return fn
    return register


def _cylinder_method(degree):
    def fit(points, settings):
        cylinder = fit_bent_cylinder(points, degree)
        if cylinder is None:
            return None
        curve = cylinder.centreline(200)
        plane = plane_from_curve(curve, settings)
        return None if plane is None else Estimate(plane, curve, cylinder.radius)
    return fit


method("bent cylinder, degree 3")(_cylinder_method(3))
method("straight cylinder (degree 1)")(_cylinder_method(1))


@method("slice centroids")
def slice_centroids(points, settings, slice_mm=4.0, min_points=5):
    """Cut the cloud into slabs perpendicular to its PCA axis; the slab centroids form the centreline."""
    centre = points.mean(axis=0)
    axis = np.linalg.svd(points - centre, full_matrices=False)[2][0]
    along = (points - centre) @ axis
    edges = np.arange(along.min(), along.max() + slice_mm, slice_mm)
    index = np.digitize(along, edges)
    curve = np.array([points[index == k].mean(axis=0) for k in np.unique(index)
                      if np.count_nonzero(index == k) >= min_points])
    if len(curve) < 2:
        return None
    plane = plane_from_curve(curve, settings)
    return None if plane is None else Estimate(plane, curve)


@method("plane on raw points")
def raw_points_plane(points, settings):
    """Baseline: the image plane fitted directly to the surface points, no centreline."""
    plane = fit_image_plane(points, settings.roll_weight, yaw_hint=0.0, up=settings.up)
    return None if plane is None else Estimate(plane)


# --------------------------------------------------------------------------- evaluation

def plane_errors(estimate, truth, true_curve, true_radius):
    n_est, n_true = estimate.plane.normal, truth.normal
    same_side = np.sign(n_est @ n_true) or 1.0  # n and -n are the same plane (roll flips with n)
    distances = (true_curve - estimate.plane.point) @ n_est
    return {
        "angle": np.degrees(np.arccos(min(1.0, abs(n_est @ n_true)))),
        "roll err": np.degrees(abs(same_side * estimate.plane.roll - truth.roll)),
        "dist": float(np.sqrt(np.mean(distances ** 2))),
        "radius err": np.nan if estimate.radius is None else abs(estimate.radius - true_radius),
    }


def evaluate(vessel, args, settings):
    """Metrics per method over args.trials point sets: name -> {metric: list, "fails": int}."""
    rng = np.random.default_rng(args.seed)
    true_curve = vessel.centreline(400)
    truth = plane_from_curve(true_curve, settings)
    metrics = {name: {"time": [], "fails": 0} for name in METHODS}
    for _ in range(args.trials):
        points = sample_surface(vessel, args.points, args.noise, args.outliers, rng, args.quadrants)
        for name, fit in METHODS.items():
            start = time.perf_counter()
            estimate = fit(points, settings)
            elapsed = 1e3 * (time.perf_counter() - start)
            if estimate is None:
                metrics[name]["fails"] += 1
                continue
            metrics[name]["time"].append(elapsed)
            for key, value in plane_errors(estimate, truth, true_curve, vessel.radius).items():
                metrics[name].setdefault(key, []).append(value)
    return metrics


def print_table(vessel, args, settings):
    true_curve = vessel.centreline(400)
    truth = plane_from_curve(true_curve, settings)
    print(f"\n{vessel.name}: radius {vessel.radius:g} mm, {args.points} points ({QUADRANTS[args.quadrants]}), "
          f"noise {args.noise:g} mm, outliers {100 * args.outliers:g} %, {args.trials} trials")
    if truth is None:
        print("no true image plane (the centreline is closest to a plane parallel to the skin; "
              "bend less sideways or raise --roll-weight)")
        return
    floor = np.sqrt(np.mean(((true_curve - truth.point) @ truth.normal) ** 2))
    print(f"true plane: roll {np.degrees(truth.roll):+.1f} deg, true centreline {floor:.2f} mm RMS from it")
    metrics = evaluate(vessel, args, settings)
    columns = ["angle", "roll err", "dist", "radius err", "time"]
    units = ["deg", "deg", "mm", "mm", "ms"]
    width = max(len(name) for name in metrics)
    header = f"{'method':<{width}}  " + "  ".join(f"{c + ' ' + u:>15}" for c, u in zip(columns, units)) + "  fails"
    print(header + "\n" + "-" * len(header))
    for name, values in metrics.items():
        cells = []
        for column in columns:
            v = np.asarray(values.get(column, []), dtype=float)
            v = v[np.isfinite(v)]
            cells.append(f"{v.mean():7.2f} ± {v.std():5.2f}" if len(v) else f"{'-':>15}")
        print(f"{name:<{width}}  " + "  ".join(f"{c:>15}" for c in cells) + f"  {values['fails']:>5}")


# --------------------------------------------------------------------------- interactive view

LAYER_KEYS = {"g": "vessel", "h": "points", "l": "truth", "o": "estimate", "k": "skin"}
HELP = ("grey: true vessel, points   black: true centreline, plane outline   blue: estimate\n"
        "space: new points   n: next scenario   y: stretch y\n"
        "toggle  g: vessel  h: points  l: truth  o: estimate  k: skin")


class Viewer:
    """PyVista window, one linked subplot per method; see the module docstring for the keys."""

    def __init__(self, scenario_keys, args, settings, off_screen=False):
        import pyvista as pv
        self.pv = pv
        self.scenario_keys, self.args, self.settings = scenario_keys, args, settings
        self.scenario, self.sample, self.stretch = 0, 0, 1.0
        self.visible = {"vessel": True, "points": True, "truth": True, "estimate": True, "skin": False}
        self.actors = {layer: [] for layer in self.visible}
        self.printed = set()

        n = len(METHODS)
        cols = int(np.ceil(np.sqrt(n)))
        self.cells = [(k // cols, k % cols) for k in range(n)]
        self.plotter = pv.Plotter(shape=(int(np.ceil(n / cols)), cols), window_size=(1600, 1000),
                                  off_screen=off_screen, border_color=MUTED)
        self.plotter.set_background("white")
        for key, layer in LAYER_KEYS.items():
            self.plotter.add_key_event(key, lambda layer=layer: self.toggle(layer))
        self.plotter.add_key_event("space", self.resample)
        self.plotter.add_key_event("n", self.next_scenario)
        self.plotter.add_key_event("y", self.toggle_stretch)

    # ---- key actions
    def toggle(self, layer):
        self.visible[layer] = not self.visible[layer]
        for actor in self.actors[layer]:
            actor.SetVisibility(self.visible[layer])
        self.plotter.render()

    def resample(self):
        self.sample += 1
        self.draw()

    def next_scenario(self):
        self.scenario = (self.scenario + 1) % len(self.scenario_keys)
        self.sample = 0
        self.draw(reset_camera=True)

    def toggle_stretch(self):
        self.stretch = 1.0 if self.stretch > 1 else 4.0
        for renderer in self.plotter.renderers:
            renderer.set_scale(yscale=self.stretch, reset_camera=False)
        self.plotter.render()

    # ---- drawing
    def _add(self, layer, mesh, **style):
        actor = self.plotter.add_mesh(mesh, reset_camera=False, **style)
        actor.SetVisibility(self.visible[layer])
        self.actors[layer].append(actor)

    def _quad(self, corners):
        return self.pv.PolyData(np.asarray(corners, dtype=float), faces=[4, 0, 1, 2, 3])

    def _tube(self, curve, radius=0.4):
        return self.pv.lines_from_points(np.asarray(curve, dtype=float)).tube(radius=radius)

    def draw(self, reset_camera=False):
        pv, args, settings = self.pv, self.args, self.settings
        key = self.scenario_keys[self.scenario]
        vessel = SCENARIOS[key]
        if args.radius is not None:
            vessel = Vessel(vessel.name, vessel.centre, vessel.s_range, args.radius)
        if key not in self.printed:
            print_table(vessel, args, settings)
            self.printed.add(key)

        rng = np.random.default_rng([args.seed, self.scenario, self.sample])
        points = sample_surface(vessel, args.points, args.noise, args.outliers, rng, args.quadrants)
        true_curve = vessel.centreline(400)
        truth = plane_from_curve(true_curve, settings)
        depth = true_curve[:, 2].max() + vessel.radius + 5.0
        lo, hi = points.min(axis=0) - 10.0, points.max(axis=0) + 10.0
        skin = self._quad([[lo[0], lo[1], 0], [hi[0], lo[1], 0], [hi[0], hi[1], 0], [lo[0], hi[1], 0]])
        surface = pv.StructuredGrid(*vessel.surface())
        cloud = pv.PolyData(points)
        self.plotter.title = (f"Fitting comparison: {vessel.name}, sample {self.sample}, {args.points} points "
                              f"({QUADRANTS[args.quadrants]}), noise {args.noise:g} mm, "
                              f"outliers {100 * args.outliers:g} %")

        self.actors = {layer: [] for layer in self.visible}
        for cell, (name, fit) in zip(self.cells, METHODS.items()):
            self.plotter.subplot(*cell)
            self.plotter.renderer.clear_actors()
            self._add("skin", skin, color=MUTED, opacity=0.12)
            self._add("vessel", surface, color=MUTED, opacity=0.18, smooth_shading=True)
            self._add("points", cloud, color=INK_2, opacity=0.6, point_size=4, render_points_as_spheres=True)
            self._add("truth", self._tube(true_curve), color=INK)
            if truth is not None:
                self._add("truth", self._quad(truth.patch(true_curve, depth, 5.0)), color=INK,
                          style="wireframe", line_width=2, lighting=False)

            estimate = fit(points, settings)
            lines = [name]
            if estimate is None:
                lines.append("no plane (fit failed)")
            else:
                if estimate.curve is not None:
                    self._add("estimate", self._tube(estimate.curve), color=ESTIMATE)
                self._add("estimate", self._quad(estimate.plane.patch(true_curve, depth, 5.0)),
                          color=ESTIMATE, opacity=0.25, show_edges=True, edge_color=ESTIMATE, line_width=2,
                          lighting=False)
                if truth is None:
                    lines.append("no true plane to compare with")
                else:
                    e = plane_errors(estimate, truth, true_curve, vessel.radius)
                    lines.append(f"angle {e['angle']:.1f} deg, roll error {e['roll err']:.1f} deg")
                    lines.append(f"vessel {e['dist']:.2f} mm RMS from plane")
                if estimate.radius is not None:
                    lines.append(f"radius {estimate.radius:.2f} mm (true {vessel.radius:g})")
            self.plotter.add_text("\n".join(lines), position="upper_left", font_size=10, color=INK, name="info")
            self.plotter.renderer.set_scale(yscale=self.stretch, reset_camera=False)

        self.plotter.subplot(*self.cells[0])
        self.plotter.add_text(HELP, position="lower_left", font_size=8, color=INK_2, name="help")
        if reset_camera:
            self._reset_camera(points, depth)
        self.plotter.render()

    def _reset_camera(self, points, depth):
        """Oblique view from above the skin (z < 0), depth pointing down the screen."""
        focus = np.array([*points[:, :2].mean(axis=0), depth / 2])
        self.plotter.subplot(*self.cells[0])
        self.plotter.camera_position = [tuple(focus + [-60.0, -110.0, -70.0]), tuple(focus), (0.0, 0.0, -1.0)]
        self.plotter.reset_camera()

    def show(self, screenshot=None):
        self.draw()
        self.plotter.link_views()
        points = sample_surface(SCENARIOS[self.scenario_keys[0]], 50, 0.0, 0.0, np.random.default_rng(0), "all")
        self._reset_camera(points, points[:, 2].max() + 8.0)
        if screenshot is not None:
            self.plotter.screenshot(str(screenshot))
            print(f"wrote {screenshot}")
            self.plotter.close()
        else:
            self.plotter.show()


# --------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenario", choices=[*SCENARIOS, "all"], default="arc",
                        help="scenario shown first (n cycles through all); with --no-view, the one evaluated")
    parser.add_argument("--points", type=int, default=600, help="points sampled per point set")
    parser.add_argument("--noise", type=float, default=0.3, help="Gaussian noise std per axis, mm")
    parser.add_argument("--outliers", type=float, default=0.0, help="fraction of points replaced by outliers")
    parser.add_argument("--quadrants", choices=list(QUADRANTS), default="13",
                        help="skin-plane quadrants (seen from above) the points come from: "
                             "13 = I + III, 24 = II + IV, all = whole surface")
    parser.add_argument("--radius", type=float, default=None, help="vessel radius, mm (default: scenario's)")
    parser.add_argument("--roll-weight", type=float, default=1.0, help="plane_fit roll weight, mm^2")
    parser.add_argument("--trials", type=int, default=20, help="point sets for the statistics table")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-view", action="store_true", help="only print the statistics")
    parser.add_argument("--screenshot", type=Path, default=None, help="render off screen to this picture")
    args = parser.parse_args()

    settings = PlaneSettings(roll_weight=args.roll_weight)
    keys = list(SCENARIOS)
    if args.no_view:
        for key in keys if args.scenario == "all" else [args.scenario]:
            vessel = SCENARIOS[key]
            if args.radius is not None:
                vessel = Vessel(vessel.name, vessel.centre, vessel.s_range, args.radius)
            print_table(vessel, args, settings)
        return
    start = 0 if args.scenario == "all" else keys.index(args.scenario)
    viewer = Viewer(keys[start:] + keys[:start], args, settings, off_screen=args.screenshot is not None)
    viewer.show(args.screenshot)


if __name__ == "__main__":
    main()
