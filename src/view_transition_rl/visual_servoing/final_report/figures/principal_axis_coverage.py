"""Figure: principal axes of a noisy point cloud on a cylinder covered in two opposite quarter circles.

A straight cylinder (radius 3 mm, length 40 mm) lies along x through the origin. Points are
sampled uniformly on its surface and given Gaussian noise; only those whose noisy position
seen from above (the x-y plane) lies in the covered quarter circles (radius COVER_RADIUS
around the origin) are kept, so every point lies in the covered area. The cloud is centred
at (0, 0, 0) by construction (the cylinder is centred there and the two quarter circles are
point symmetric); the principal axes go through its actual mean, printed as well. The angle
theta is measured in the x-y plane from the cylinder axis (+x), like the image plane of a
probe rotated about its own axis; a plane at angle theta covers theta and theta + 180 deg.
Covered: theta in [0, 90] + [180, 270] deg, two opposite quarter circles.

Top: 3D view. Bottom: top view, with the covered quarter circles shaded. Both show the three
principal axes of the cloud (PCA: the eigenvectors of its covariance; the first is the axis
fit_bent_cylinder starts from) against the true cylinder axis (dashed). Each axis spans
+-AXIS_SPAN standard deviations along it, i.e. it is scaled by the square root of its
eigenvalue (the eigenvalues are variances; scaled by the eigenvalue itself, the second and
third axes would be too short to see). The top view shows the axes' projections, so an axis
along z appears as a point. The script prints the point count, the eigenvalues and the 3D
angle between the first principal axis and the cylinder axis for the caption.

python principal_axis_coverage.py    writes principal_axis_coverage.png next to this script
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

# Times for the report; Times-like fallbacks where Times New Roman is not installed (e.g. Linux).
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"]
plt.rcParams["mathtext.fontset"] = "stix"  # Times-like math, for symbols Times lacks (e.g. "in")

RADIUS, HALF_LENGTH = 3.0, 20.0  # cylinder, mm
DENSITY = 5.0                    # points per mm^2 of cylinder surface
NOISE = 0.3                      # Gaussian noise std per axis, mm
SEED = 1
SECTORS = [(0.0, 90.0), (180.0, 270.0)]  # covered theta sectors in deg: quadrants I + III
COVER_RADIUS = 18.0                      # radius of the covered quarter circles, mm
AXIS_SPAN = 1.0                          # principal axes drawn over +-AXIS_SPAN standard deviations

# 1st, 2nd, 3rd principal axis: reference palette slots 1 (blue), 8 (red) and an amber.
AXIS_COLOURS = ["#2a78d6", "#e34948", "#e8a33d"]
AXIS_NAMES = ["1st", "2nd", "3rd"]
COVERED = "#1baf7a"  # covered quarter circles: slot 3 (aqua)
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#8c8c8c"

LIMITS = np.array([[-22.0, 22.0], [-12.0, 12.0], [-8.0, 8.0]])  # 3D view: x, y, z, mm (equal scale)
TOP_LIMITS = np.array([[-22.0, 22.0], [-5.0, 5.0]])           # top view: x, y, mm (circles cut off)


def in_coverage(xy, sectors, radius):
    """Mask of (n, 2) points within radius of the origin whose polar angle theta (deg, from +x)
    lies in one of the sectors."""
    theta = np.degrees(np.arctan2(xy[:, 1], xy[:, 0])) % 360.0
    in_sector = np.any([(theta >= lo) & (theta <= hi) for lo, hi in sectors], axis=0)
    return in_sector & (np.linalg.norm(xy, axis=1) <= radius)


def sample_cloud(sectors, rng):
    """Noisy surface points whose noisy x-y position lies in the covered quarter circles; (n, 3)."""
    n = int(DENSITY * 2 * np.pi * RADIUS * 2 * HALF_LENGTH)
    x = rng.uniform(-HALF_LENGTH, HALF_LENGTH, n)
    phi = rng.uniform(0.0, 2 * np.pi, n)
    points = np.column_stack([x, RADIUS * np.cos(phi), RADIUS * np.sin(phi)])
    points += NOISE * rng.standard_normal(points.shape)
    return points[in_coverage(points[:, :2], sectors, COVER_RADIUS)]  # decided after the noise


def principal_axes(points):
    """Eigenvalues (3,) of the covariance, largest first, and the matching unit eigenvectors as
    rows (3, 3), each with its largest component positive."""
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(points.T))
    order = np.argsort(eigenvalues)[::-1]
    axes = eigenvectors[:, order].T
    axes *= np.sign(axes[np.arange(3), np.argmax(np.abs(axes), axis=1)])[:, None]
    return eigenvalues[order], axes


def axis_segments(eigenvalues, axes, centre):
    """(3, 2, 3) end points of the principal axes through centre: +-AXIS_SPAN * sqrt(eigenvalue) along each."""
    half_lengths = AXIS_SPAN * np.sqrt(eigenvalues)
    return np.stack([centre + np.outer([-h, h], a) for h, a in zip(half_lengths, axes)])


def sector_polygon(lo, hi, radius, step=0.5):
    """(m, 2) corners of the circular sector [lo, hi] deg of the given radius around the origin."""
    theta = np.radians(np.arange(lo, hi + step / 2, step))
    return np.vstack([[0.0, 0.0], radius * np.column_stack([np.cos(theta), np.sin(theta)])])


def draw_3d(ax, points, segments):
    ax.scatter(*points.T, s=2.5, color=INK_2, alpha=0.55, depthshade=False, linewidths=0)
    ax.plot([LIMITS[0, 0], LIMITS[0, 1]], [0, 0], [0, 0], color=INK, lw=1.6, ls="--", label="cylinder axis")
    for segment, colour, name in zip(segments, AXIS_COLOURS, AXIS_NAMES):
        ax.plot(*segment.T, color=colour, lw=2.6, label=f"{name} principal axis")
    ax.set_xlim(*LIMITS[0])
    ax.set_ylim(*LIMITS[1])
    ax.set_zlim(*LIMITS[2])
    ax.set_box_aspect(np.ptp(LIMITS, axis=1), zoom=1.2)  # equal scale: the cylinder stays round
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x (mm)", fontsize=17, color=INK_2, labelpad=12)
    ax.set_ylabel("y (mm)", fontsize=17, color=INK_2, labelpad=8)
    ax.set_zlabel("z (mm)", fontsize=17, color=INK_2, labelpad=4)
    ax.tick_params(labelsize=14, labelcolor=INK_2, pad=0)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_yticks([-10, 0, 10])
    ax.set_zticks([-5, 0, 5])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white")
        pane.set_edgecolor(GRID)


def draw_top(ax, points, segments, sectors):
    """Seen from above: covered quarter circles, cylinder outline, points and the axes in x-y."""
    for lo, hi in sectors:
        ax.add_patch(Polygon(sector_polygon(lo, hi, COVER_RADIUS), closed=True, facecolor=COVERED,
                             alpha=0.2, edgecolor=COVERED, lw=1.0, zorder=0))
    ax.axhline(0, color=GRID, lw=0.8, zorder=1)
    ax.axvline(0, color=GRID, lw=0.8, zorder=1)
    for side in (-RADIUS, RADIUS):  # cylinder outline seen from above
        ax.plot([-HALF_LENGTH, HALF_LENGTH], [side, side], color=GRID, lw=0.8, ls=":", zorder=1)
    ax.scatter(points[:, 0], points[:, 1], s=2.5, color=INK_2, alpha=0.55, linewidths=0, zorder=2)
    ax.plot(TOP_LIMITS[0], [0, 0], color=INK, lw=1.6, ls="--", zorder=3)
    for segment, colour in zip(segments, AXIS_COLOURS):  # projections onto the x-y plane
        ax.plot(*segment[:, :2].T, color=colour, lw=2.6, solid_capstyle="round", zorder=4)
    ax.set_xlim(*TOP_LIMITS[0])
    ax.set_ylim(*TOP_LIMITS[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (mm)", fontsize=17, color=INK_2)
    ax.set_ylabel("y (mm)", fontsize=17, color=INK_2)
    ax.tick_params(labelsize=14, labelcolor=INK_2)
    ax.set_xticks([-20, -10, 0, 10, 20])
    ax.set_yticks([-5, 0, 5])
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.set_title("top view (x-y plane)", fontsize=17, color=INK_2, loc="left")


def main():
    rng = np.random.default_rng(SEED)
    points = sample_cloud(SECTORS, rng)
    eigenvalues, axes = principal_axes(points)
    centre = points.mean(axis=0)
    segments = axis_segments(eigenvalues, axes, centre)
    print(f"cloud mean {np.round(centre, 3)} mm")
    angle = np.degrees(np.arccos(min(1.0, abs(axes[0, 0]))))  # 1st axis to the cylinder axis (+x)
    sector_text = " + ".join(f"[{lo:g}, {hi:g}]" for lo, hi in SECTORS)
    print(f"theta in {sector_text} deg: {len(points)} points, "
          f"1st principal axis {angle:.1f} deg from the cylinder axis")  # for the caption
    for name, value, axis in zip(AXIS_NAMES, eigenvalues, axes):
        print(f"  {name} principal axis: eigenvalue {value:.2f} mm^2 (std {np.sqrt(value):.2f} mm), "
              f"direction {np.round(axis, 3)}")

    fig = plt.figure(figsize=(7.5, 7.0), facecolor="white")
    grid = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.45], hspace=0.12)
    ax3d = fig.add_subplot(grid[0], projection="3d")
    draw_3d(ax3d, points, segments)
    draw_top(fig.add_subplot(grid[1]), points, segments, SECTORS)
    handles, labels = ax3d.get_legend_handles_labels()
    order = [0, 2, 1, 3]  # the legend fills columns first: rows "cylinder, 1st" and "2nd, 3rd"
    fig.legend([handles[k] for k in order], [labels[k] for k in order], loc="lower center", ncol=2,
               frameon=False, fontsize=17, bbox_to_anchor=(0.5, -0.14))
    fig.subplots_adjust(left=0.04, right=0.98, bottom=0.08, top=0.95)

    out = Path(__file__).with_suffix(".png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
