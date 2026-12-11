"""Static figures (matplotlib, Agg). Palette: fixed categorical order, thin marks,
recessive grid, legend + direct labels, text in text inks."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

PAL = {
    "vislam": "#257de0",        # slot 1 blue  - proposed method
    "vio_no_markers": "#f47230",  # slot 2 orange
    "filter": "#00b894",        # slot 3 aqua
    "imu_only": "#ec4647",      # slot 8 red
    "visual_only": "#6a4ce2",   # slot 7 violet
    "gt": "#191919",
}
LABEL = {
    "vislam": "VI-SLAM + ArUco (batch, proposed)",
    "filter": "Causal filter (IMU + ArUco)",
    "vio_no_markers": "Inertial(+VO) odometry, no ArUco after init",
    "imu_only": "IMU-only dead reckoning",
    "visual_only": "Visual-only (VO + ArUco, no IMU)",
    "gt": "Ground truth",
}
TXT, TXT2, GRID = "#191919", "#666666", "#e3e3e3"


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=TXT2, labelsize=8)
    ax.xaxis.label.set_color(TXT2)
    ax.yaxis.label.set_color(TXT2)
    ax.title.set_color(TXT)


def draw_markers(ax, map_T, covs=None, L=0.16, label=True, color="#191919"):
    for i, T in sorted(map_T.items()):
        c = T[:3, 3]
        x = T[:3, 0]
        n = T[:3, 2]
        a, b = c - x * L * 1.5, c + x * L * 1.5
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=3, solid_capstyle="butt", zorder=5)
        ax.annotate("", xy=(c[0] + n[0] * 0.35, c[1] + n[1] * 0.35), xytext=(c[0], c[1]),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1), zorder=5)
        if covs is not None and i in covs and covs[i] is not None:
            P = np.asarray(covs[i])[:2, :2]
            w, V = np.linalg.eigh(P)
            w = np.maximum(w, 1e-10)
            ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
            ax.add_patch(Ellipse(c[:2], 2 * 2 * np.sqrt(w[1]), 2 * 2 * np.sqrt(w[0]), angle=ang,
                                 fill=False, ec="#f47230", lw=1, ls="--", zorder=4))
        if label:
            ax.text(c[0] - n[0] * 0.22, c[1] - n[1] * 0.22, f"M{i}", ha="center", va="center",
                    fontsize=9, color=TXT, weight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def floorplan(path, traj, map_T, covs=None, status=None, title="", gt=None, gt_map=None, L=0.16, show=None):
    fig, ax = plt.subplots(figsize=(8, 6.4), dpi=130)
    _style(ax)
    show = show or list(traj)
    if gt is not None:
        ax.plot(gt[:, 0], gt[:, 1], color=PAL["gt"], lw=1.2, ls=":", label=LABEL["gt"], zorder=2)
    if gt_map is not None:
        for i, T in gt_map.items():
            ax.plot(T[0, 3], T[1, 3], "x", color=TXT2, ms=7, zorder=3)
    for name in show:
        p = traj[name]
        lw = 2.0 if name == "vislam" else 1.2
        ax.plot(p[:, 0], p[:, 1], color=PAL.get(name, "#888"), lw=lw, label=LABEL.get(name, name),
                zorder=3 if name == "vislam" else 2, alpha=1 if name == "vislam" else 0.85)
    if status is not None and "vislam" in traj:
        p = traj["vislam"]
        m = status == 1
        ax.plot(p[m, 0], p[m, 1], "o", ms=2.5, color=PAL["vislam"], mec="white", mew=0.3, zorder=4,
                label="keyframe with ArUco correction")
        ax.plot(p[0, 0], p[0, 1], "s", ms=8, color=TXT, zorder=6)
        ax.text(p[0, 0], p[0, 1] + 0.12, "start", fontsize=8, color=TXT, ha="center")
        ax.plot(p[-1, 0], p[-1, 1], "^", ms=8, color=TXT, zorder=6)
        ax.text(p[-1, 0], p[-1, 1] + 0.12, "end", fontsize=8, color=TXT, ha="center")
    draw_markers(ax, map_T, covs, L)
    ax.set_aspect("equal", "datalim")
    ax.set_xlabel("x  [m]  (world, gravity-aligned)")
    ax.set_ylabel("y  [m]")
    ax.set_title(title, fontsize=11, loc="left")
    ax.legend(fontsize=7.5, loc="best", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def view3d(path, p, map_T, title="", L=0.16):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(7, 5.5), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=PAL["vislam"], lw=1.6)
    corners = np.array([[-L / 2, L / 2, 0, 1], [L / 2, L / 2, 0, 1], [L / 2, -L / 2, 0, 1], [-L / 2, -L / 2, 0, 1], [-L / 2, L / 2, 0, 1]]).T
    for i, T in map_T.items():
        c = (T @ (corners * np.array([[2.5], [2.5], [1], [1]])))[:3]
        ax.plot(c[0], c[1], c[2], color=TXT, lw=1.5)
        ax.text(T[0, 3], T[1, 3], T[2, 3] + 0.25, f"M{i}", fontsize=8, color=TXT)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_zlabel("z [m]")
    ax.set_title(title, fontsize=10, loc="left")
    allp = np.vstack([p] + [T[:3, 3][None] for T in map_T.values()])
    mid = allp.mean(0)
    r = np.ptp(allp, 0).max() / 2 + 0.3
    ax.set_xlim(mid[0] - r, mid[0] + r)
    ax.set_ylim(mid[1] - r, mid[1] + r)
    ax.set_zlim(mid[2] - r / 2, mid[2] + r / 2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def outage_plot(path, summary, title="Marker-outage experiment (real data)"):
    D = sorted(float(k) for k in summary)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=130)
    _style(ax)
    series = [("imu_pos_rmse_m", "IMU propagation (causal)", PAL["imu_only"]),
              ("cv_pos_rmse_m", "Gyro + constant velocity (causal)", PAL["vio_no_markers"]),
              ("static_pos_rmse_m", "Hold last pose", "#999999"),
              ("smooth_mid_pos_rmse_m", "Batch VI-SLAM, markers withheld (mid-gap)", PAL["vislam"])]
    for key, lab, col in series:
        y = [summary[str(d) if str(d) in summary else f"{d}"].get(key, np.nan) for d in D]
        ax.plot(D, y, "o-", color=col, lw=2, ms=6, label=lab)
        ax.text(D[-1] + 0.04, y[-1], f"{y[-1]*100:.0f} cm", fontsize=8, color=TXT2, va="center")
    ax.set_xlabel("marker-outage duration [s]")
    ax.set_ylabel("position error RMSE [m]")
    ax.set_title(title, fontsize=11, loc="left")
    ax.legend(fontsize=8, frameon=False)
    ax.set_xlim(min(D) - 0.1, max(D) + 0.35)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def timeline(path, kf_t, status, obs, vo_tracks=None, title="Sensor / landmark timeline"):
    fig, ax = plt.subplots(figsize=(10, 2.6), dpi=130)
    _style(ax)
    ids = sorted({o["id"] for o in obs})
    for o in obs:
        ax.plot(kf_t[o["k"]], o["id"], "|", color=PAL["vislam"], ms=9)
    ax.set_yticks(ids)
    ax.set_yticklabels([f"M{i}" for i in ids])
    gaps = status != 1
    s = None
    for k in range(len(kf_t)):
        if gaps[k] and s is None:
            s = k
        if (not gaps[k] or k == len(kf_t) - 1) and s is not None:
            ax.axvspan(kf_t[s], kf_t[k], color="#f47230", alpha=0.12, lw=0)
            s = None
    ax.set_xlabel("time [s]   (shaded = no marker visible: VIO propagation only)")
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sync_plot(path, offsets, corr, best):
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=130)
    _style(ax)
    ax.plot(offsets, corr, color=PAL["vislam"], lw=2)
    ax.axvline(best, color=TXT2, lw=1, ls="--")
    ax.text(best, max(corr), f"  d = {best*1000:.0f} ms", fontsize=8, color=TXT, va="top")
    ax.set_xlabel("candidate offset d [s]  (t_imu = t_cam + d)")
    ax.set_ylabel("correlation VO vs gyro")
    ax.set_title("Camera-IMU time offset", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def bar_compare(path, names, values, ylabel, title, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(7, 3.6), dpi=130)
    _style(ax)
    x = np.arange(len(names))
    ax.bar(x, values, color=[PAL.get(n, "#888") for n in names], width=0.6, edgecolor="white", linewidth=2)
    for xi, v in zip(x, values):
        ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=TXT)
    ax.set_xticks(x)
    short = {"vislam": "VI-SLAM\n(proposed)", "filter": "causal\nfilter", "vio_no_markers": "inertial odom.\nno ArUco", "imu_only": "IMU-only", "visual_only": "visual-only\n(no IMU)"}
    ax.set_xticklabels([short.get(n, n) for n in names], fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cost_curve(path, d, c, best):
    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=130)
    _style(ax)
    ax.plot(np.array(d) * 1000, c, "o-", color=PAL["vislam"], lw=2, ms=4)
    ax.axvline(best * 1000, color=TXT2, lw=1, ls="--")
    ax.text(best * 1000, max(c), f"  d = {best*1000:.0f} ms", fontsize=8, color=TXT, va="top")
    ax.set_xlabel("camera-IMU time offset d [ms]")
    ax.set_ylabel("joint VI-SLAM cost")
    ax.set_title("Time offset by joint-cost minimisation", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
