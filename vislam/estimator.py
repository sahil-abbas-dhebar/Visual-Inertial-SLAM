"""Visual-inertial SLAM back end with ArUco landmark factors.

State (one node per camera keyframe k, world frame W = gravity aligned, z up):
    R_k  = R_W_Ck   camera orientation        (3, parameterised as Exp(phi_k) R0_k)
    p_k  = camera centre in W                 (3)
    v_k  = velocity in W                      (3)
Global states:  b_g gyro bias (3), b_a linear-accelerometer bias (3)
Landmarks:      T_W_Mj for every marker j except the gauge anchor (6 each)

Factors (whitened residuals; see docs for the noise model):
    gyro      Log( dR_C(meas, b_g)^T  R_k^T R_k+1 )
    imu-vel   v_k+1 - v_k - R_k R_C_B (dv + Jv b_a)
    imu-pos   p_k+1 - p_k - v_k dt - R_k R_C_B (dp + Jp b_a)
    tilt      horizontal part of R_k R_C_B g_up(meas)   (gravity direction)
    marker    t: R_k^T (m_j - p_k) - t_C_M(meas)      (camera-frame, per-axis sigma)
              r: Log( R_C_M(meas)^T R_k^T R_W_Mj )      (Huber-robust)
    vo-dir    R_k^T (p_k+1 - p_k)  x  u(meas)           (Cauchy-robust, optional)
    vo-rot    Log( R_vo^T R_k^T R_k+1 )                (only for visual-only baseline)
    cv-prior  p_k+1 - 2 p_k + p_k-1                     (only when IMU is disabled)
    priors    b_g, b_a

The optimiser is Levenberg-Marquardt (scipy least_squares, TRF) with a sparse
finite-difference Jacobian. A causal forward pass ("filter") supplies the
initial guess and is itself reported as a baseline.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .geometry import exp_so3, log_so3, make_T, inv_T, gravity_aligned_frame

EZ = np.array([0.0, 0.0, 1.0])


@dataclass
class Session:
    """Everything the back end needs, independent of where it came from."""
    kf_t: np.ndarray                  # keyframe times (camera clock)
    kf_frame: np.ndarray              # video frame index of each keyframe
    pre: object | None                # imu.Preint or None (visual only)
    R_B_C: np.ndarray
    obs: list                         # list of dict(k, id, R (R_C_M), t (t_C_M), amb, corners)
    vo: list = field(default_factory=list)   # list of VOEdge with k0,k1 keyframe indices
    K: np.ndarray | None = None
    dist: np.ndarray | None = None
    marker_length: float = 0.16
    name: str = ""


@dataclass
class Options:
    use_markers: str = "all"          # all | init | none
    use_imu: bool = True
    use_vo_dir: bool = True
    use_vo_rot: bool = False
    use_tilt: bool = True
    cv_prior: bool = False
    fixed_map: dict | None = None     # id -> T_W_M (relocalisation / map-based localisation)
    anchor_id: int | None = None
    sigma_gyro_deg: float = 0.25
    sigma_v: float = 0.03
    sigma_p: float = 0.004
    sigma_tilt_deg: float = 2.0
    sigma_marker_rot_deg: float = 3.0
    sigma_vo_rot_deg: float = 2.0
    sigma_vo_dir: float = 0.01
    sigma_cv: float = 0.02
    sigma_bg: float = 0.003           # residual bias of a runtime-calibrated phone gyro (rad/s)
    sigma_ba: float = 0.15
    huber_marker: float = 2.0
    sigma_vz: float = 0.12            # handheld-walking prior on vertical speed (m/s); None disables
    max_iter: int = 40
    init_window_s: float = 0.6        # markers used for the "init" mode


def marker_sigmas(tz):
    lat = 0.004 + 0.006 * tz
    dep = 0.008 + 0.02 * tz * tz
    return np.array([lat, lat, dep])


def _huber_scale(s, d):
    s = np.maximum(s, 1e-12)
    rho = np.where(s <= d * d, s, 2 * d * np.sqrt(s) - d * d)
    return np.sqrt(rho / s)


def _cauchy_scale(s, c):
    s = np.maximum(s, 1e-12)
    return np.sqrt(c * c * np.log1p(s / (c * c)) / s)


# ---------------------------------------------------------------------------
# initialisation / causal filter
# ---------------------------------------------------------------------------

def world_from_first_marker(sess: Session, anchor_id=None):
    """Define W: origin at the anchor marker centre, z up (gravity), x along the
    horizontal projection of the marker x axis. Returns (anchor_id, T_W_M_anchor, k_first)."""
    obs = sorted(sess.obs, key=lambda o: o["k"])
    if not obs:
        raise ValueError("No marker observations: cannot define a world frame")
    first = obs[0] if anchor_id is None else next(o for o in obs if o["id"] == anchor_id)
    aid, k = first["id"], first["k"]
    R_C_M = first["R"]
    if sess.pre is not None:
        up_B = sess.pre.gup[k]
        up_C = sess.R_B_C.T @ up_B
        up_M = R_C_M.T @ up_C
        R_W_M = gravity_aligned_frame(-up_M, np.array([1.0, 0, 0]))
    else:
        # visual only: assume the marker is mounted vertically (its y axis is up):
        # columns are the marker axes expressed in W (x->x, y->z, z->-y)
        R_W_M = np.column_stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).astype(float)
    return aid, make_T(R_W_M, np.zeros(3)), k


def _pnp_cam_pose(T_W_M, o):
    T_C_M = make_T(o["R"], o["t"])
    return T_W_M @ inv_T(T_C_M)


def forward_filter(sess: Session, opt: Options):
    """Causal pass: gyro/IMU propagation; on every marker observation the camera
    pose is reset from the map (known marker) or the marker is added to the map
    from the propagated pose (new marker). Velocity is re-estimated from the
    marker-derived positions. This is an intentionally simple 'filter' used for
    initialisation and as the causal baseline."""
    K = len(sess.kf_t)
    pre = sess.pre
    R_C_B = sess.R_B_C.T
    if opt.fixed_map:
        mp = {int(i): np.array(T) for i, T in opt.fixed_map.items()}
        anchor = None
        first_k = min(o["k"] for o in sess.obs if o["id"] in mp)
    else:
        anchor, T_anchor, first_k = world_from_first_marker(sess, opt.anchor_id)
        mp = {anchor: T_anchor}
    by_k = {}
    for o in sess.obs:
        by_k.setdefault(o["k"], []).append(o)
    use_ids_until = None
    if opt.use_markers == "init":
        use_ids_until = sess.kf_t[first_k] + opt.init_window_s
    Rs = np.zeros((K, 3, 3))
    ps = np.zeros((K, 3))
    vs = np.zeros((K, 3))
    status = np.zeros(K, int)  # 0 propagated, 1 marker-corrected, 2 before init
    # start
    o0 = [o for o in by_k[first_k] if o["id"] in mp][0]
    T = _pnp_cam_pose(mp[o0["id"]], o0)
    Rs[first_k], ps[first_k] = T[:3, :3], T[:3, 3]
    status[first_k] = 1
    hist = [(sess.kf_t[first_k], ps[first_k])]
    for k in range(first_k + 1, K):
        dt = sess.kf_t[k] - sess.kf_t[k - 1]
        R, p, v = Rs[k - 1], ps[k - 1], vs[k - 1]
        if pre is not None and pre.valid[k - 1]:
            RWB = R @ R_C_B
            p = p + v * dt + (RWB @ pre.dp[k - 1] if opt.use_imu else 0)
            v = v + (RWB @ pre.dv[k - 1] if opt.use_imu else 0)
            R = R @ (R_C_B @ pre.dR[k - 1] @ sess.R_B_C)
        else:
            e = next((e for e in sess.vo if e.k1 == k and e.rot_valid), None)
            if e is not None:
                R = R @ e.R
            p = p + v * dt
        allowed = by_k.get(k, [])
        if opt.use_markers == "none" and k > first_k:
            allowed = []
        if use_ids_until is not None and sess.kf_t[k] > use_ids_until:
            allowed = []
        known = [o for o in allowed if o["id"] in mp]
        if known:
            cands = [_pnp_cam_pose(mp[o["id"]], o) for o in known]
            Tm = cands[0]
            R, p = Tm[:3, :3], Tm[:3, 3]
            status[k] = 1
            hist.append((sess.kf_t[k], p))
            # velocity from recent marker positions (last ~0.4 s)
            recent = [h for h in hist if sess.kf_t[k] - h[0] < 0.45]
            if len(recent) >= 3:
                tt = np.array([h[0] for h in recent])
                pp = np.array([h[1] for h in recent])
                A = np.column_stack([tt - tt.mean(), np.ones(len(tt))])
                v = np.linalg.lstsq(A, pp, rcond=None)[0][0]
        if not opt.fixed_map:
            for o in allowed:
                if o["id"] not in mp:
                    mp[o["id"]] = make_T(R, p) @ make_T(o["R"], o["t"])
                    status[k] = max(status[k], 1)
        Rs[k], ps[k], vs[k] = R, p, v
    # keyframes before the first marker: back-propagate rotation only, hold position
    for k in range(first_k - 1, -1, -1):
        if pre is not None:
            Rs[k] = Rs[k + 1] @ (R_C_B @ pre.dR[k] @ sess.R_B_C).T
        else:
            Rs[k] = Rs[k + 1]
        ps[k] = ps[k + 1]
        status[k] = 2
    return {"R": Rs, "p": ps, "v": vs, "map": mp, "anchor": anchor, "status": status, "first_k": first_k}


# ---------------------------------------------------------------------------
# batch optimisation
# ---------------------------------------------------------------------------

class Problem:
    def __init__(self, sess: Session, opt: Options, init):
        self.s, self.o = sess, opt
        self.K = len(sess.kf_t)
        self.R0 = init["R"].copy()
        self.p0 = init["p"].copy()
        self.v0 = init["v"].copy()
        self.first_k = init["first_k"]
        mp = init["map"]
        if opt.fixed_map:
            self.fixed = {int(i): np.array(T) for i, T in opt.fixed_map.items()}
            self.free_ids = []
        else:
            self.fixed = {init["anchor"]: mp[init["anchor"]]}
            self.free_ids = sorted(i for i in mp if i != init["anchor"])
        self.anchor = init["anchor"]
        self.RM0 = {i: mp[i][:3, :3] for i in self.free_ids}
        self.mm0 = {i: mp[i][:3, 3] for i in self.free_ids}
        # which observations are used
        obs = []
        t_lim = None
        if opt.use_markers == "init":
            t_lim = sess.kf_t[self.first_k] + opt.init_window_s
        for ob in sess.obs:
            if opt.use_markers == "none" and ob["k"] != self.first_k:
                continue
            if t_lim is not None and sess.kf_t[ob["k"]] > t_lim:
                continue
            if ob["id"] in self.fixed or ob["id"] in self.free_ids:
                obs.append(ob)
        self.obs = obs
        self.mid_index = {i: n for n, i in enumerate(self.free_ids)}
        # parameter layout
        K = self.K
        self.i_phi = 0
        self.i_p = 3 * K
        self.i_v = 6 * K
        self.i_bg = 9 * K
        self.i_ba = 9 * K + 3
        self.i_m = 9 * K + 6
        self.n = self.i_m + 6 * len(self.free_ids)
        self._prepare()

    def _prepare(self):
        s, o = self.s, self.o
        K = self.K
        pre = s.pre
        self.R_C_B = s.R_B_C.T
        ks = np.arange(K - 1)
        self.use_imu = o.use_imu and pre is not None
        if self.use_imu:
            self.imu_k = ks[pre.valid[: K - 1]]
        else:
            self.imu_k = np.array([], int)
        # observations arrays
        self.ob_k = np.array([b["k"] for b in self.obs], int)
        self.ob_id = np.array([b["id"] for b in self.obs], int)
        self.ob_R = np.array([b["R"] for b in self.obs]).reshape(-1, 3, 3)
        self.ob_t = np.array([b["t"] for b in self.obs]).reshape(-1, 3)
        amb = np.array([b.get("amb", 0.0) for b in self.obs])
        self.ob_sig_t = np.array([marker_sigmas(t[2]) for t in self.ob_t]).reshape(-1, 3)
        sr = np.radians(o.sigma_marker_rot_deg) * np.where(amb > 0.6, 3.0, 1.0)
        self.ob_sig_r = sr
        self.ob_fixed = np.array([i in self.fixed for i in self.ob_id], bool)
        self.vo_dir = [e for e in s.vo if e.dir_valid and e.k1 < K] if o.use_vo_dir else []
        self.vo_rot = [e for e in s.vo if e.rot_valid and e.k1 < K] if o.use_vo_rot else []

    # -- parameter unpacking
    def unpack(self, x):
        K = self.K
        phi = x[: 3 * K].reshape(K, 3)
        R = exp_so3(phi) @ self.R0
        p = x[self.i_p: self.i_p + 3 * K].reshape(K, 3)
        v = x[self.i_v: self.i_v + 3 * K].reshape(K, 3)
        bg = x[self.i_bg: self.i_bg + 3]
        ba = x[self.i_ba: self.i_ba + 3]
        mR, mm = {}, {}
        for i, T in self.fixed.items():
            mR[i], mm[i] = T[:3, :3], T[:3, 3]
        for n, i in enumerate(self.free_ids):
            q = x[self.i_m + 6 * n: self.i_m + 6 * n + 6]
            mR[i] = exp_so3(q[:3]) @ self.RM0[i]
            mm[i] = q[3:]
        return R, p, v, bg, ba, mR, mm

    def x0(self):
        x = np.zeros(self.n)
        x[self.i_p: self.i_p + 3 * self.K] = self.p0.ravel()
        x[self.i_v: self.i_v + 3 * self.K] = self.v0.ravel()
        for n, i in enumerate(self.free_ids):
            x[self.i_m + 6 * n + 3: self.i_m + 6 * n + 6] = self.mm0[i]
        return x

    def residuals(self, x, split=False):
        s, o = self.s, self.o
        R, p, v, bg, ba, mR, mm = self.unpack(x)
        out = {}
        pre = s.pre
        K = self.K
        # gyro relative rotation
        if pre is not None:
            k = np.arange(K - 1)
            k = k[pre.valid[: K - 1]]
            corr = exp_so3(-pre.dt[k, None] * bg[None])
            dRc = self.R_C_B[None] @ (pre.dR[k] @ corr) @ s.R_B_C[None]
            E = np.einsum("nji,njk->nik", R[k], R[k + 1])
            r = log_so3(np.einsum("nji,njk->nik", dRc, E)) / np.radians(o.sigma_gyro_deg)
            out["gyro"] = r.ravel()
        if self.use_imu:
            k = self.imu_k
            RWB = R[k] @ self.R_C_B[None]
            dv = pre.dv[k] + np.einsum("nij,j->ni", pre.Jv[k], ba)
            dp = pre.dp[k] + np.einsum("nij,j->ni", pre.Jp[k], ba)
            rv = (v[k + 1] - v[k] - np.einsum("nij,nj->ni", RWB, dv)) / o.sigma_v
            rp = (p[k + 1] - p[k] - v[k] * pre.dt[k, None] - np.einsum("nij,nj->ni", RWB, dp)) / o.sigma_p
            out["imu_v"] = rv.ravel()
            out["imu_p"] = rp.ravel()
        if o.use_tilt and pre is not None:
            up = np.einsum("nij,nj->ni", R @ self.R_C_B[None], pre.gup[:K])
            out["tilt"] = (up[:, :2] / np.radians(o.sigma_tilt_deg)).ravel()
        if o.cv_prior and K > 2:
            out["cv"] = ((p[2:] - 2 * p[1:-1] + p[:-2]) / o.sigma_cv).ravel()
        if len(self.obs):
            k = self.ob_k
            RM = np.array([mR[i] for i in self.ob_id])
            MM = np.array([mm[i] for i in self.ob_id])
            tpred = np.einsum("nji,nj->ni", R[k], MM - p[k])
            rt = (tpred - self.ob_t) / self.ob_sig_t
            Rpred = np.einsum("nji,njk->nik", R[k], RM)
            rr = log_so3(np.einsum("nji,njk->nik", self.ob_R, Rpred)) / self.ob_sig_r[:, None]
            blk = np.hstack([rt, rr])
            sc = _huber_scale((blk ** 2).sum(1), o.huber_marker)
            out["marker"] = (blk * sc[:, None]).ravel()
        if self.vo_dir:
            k0 = np.array([e.k0 for e in self.vo_dir])
            k1 = np.array([e.k1 for e in self.vo_dir])
            u = np.array([e.tdir for e in self.vo_dir])
            d = np.einsum("nji,nj->ni", R[k0], p[k1] - p[k0])
            r = np.cross(d, u) / o.sigma_vo_dir
            back = np.maximum(0, -(d * u).sum(1)) / o.sigma_vo_dir
            blk = np.hstack([r, back[:, None]])
            sc = _cauchy_scale((blk ** 2).sum(1), 2.0)
            out["vo_dir"] = (blk * sc[:, None]).ravel()
        if self.vo_rot:
            k0 = np.array([e.k0 for e in self.vo_rot])
            k1 = np.array([e.k1 for e in self.vo_rot])
            Rv = np.array([e.R for e in self.vo_rot])
            E = np.einsum("nji,njk->nik", R[k0], R[k1])
            r = log_so3(np.einsum("nji,njk->nik", Rv, E)) / np.radians(o.sigma_vo_rot_deg)
            sc = _cauchy_scale((r ** 2).sum(1), 2.0)
            out["vo_rot"] = (r * sc[:, None]).ravel()
        out["prior"] = np.concatenate([bg / o.sigma_bg, ba / o.sigma_ba])
        if not self.use_imu:
            out["vel_prior"] = (v.ravel() / 10.0)
        elif o.sigma_vz:
            out["vz_prior"] = v[:, 2] / o.sigma_vz
        if split:
            return out
        return np.concatenate(list(out.values()))

    def sparsity(self):
        """Jacobian sparsity built from the same factor ordering as residuals()."""
        s, o = self.s, self.o
        K = self.K
        rows = []  # list of (n_rows, list of column index arrays)
        cols_phi = lambda k: np.arange(3 * k, 3 * k + 3)
        cols_p = lambda k: self.i_p + np.arange(3 * k, 3 * k + 3)
        cols_v = lambda k: self.i_v + np.arange(3 * k, 3 * k + 3)
        bg = self.i_bg + np.arange(3)
        ba = self.i_ba + np.arange(3)
        blocks = []
        pre = s.pre
        if pre is not None:
            for k in np.arange(K - 1)[pre.valid[: K - 1]]:
                blocks.append((3, np.concatenate([cols_phi(k), cols_phi(k + 1), bg])))
        if self.use_imu:
            for k in self.imu_k:
                blocks.append((3, np.concatenate([cols_v(k), cols_v(k + 1), cols_phi(k), ba])))
            for k in self.imu_k:
                blocks.append((3, np.concatenate([cols_p(k), cols_p(k + 1), cols_v(k), cols_phi(k), ba])))
        if o.use_tilt and pre is not None:
            for k in range(K):
                blocks.append((2, cols_phi(k)))
        if o.cv_prior and K > 2:
            for k in range(1, K - 1):
                blocks.append((3, np.concatenate([cols_p(k - 1), cols_p(k), cols_p(k + 1)])))
        for k, i in zip(self.ob_k, self.ob_id):
            c = [cols_phi(k), cols_p(k)]
            if i in self.mid_index:
                n = self.mid_index[i]
                c.append(self.i_m + 6 * n + np.arange(6))
            blocks.append((6, np.concatenate(c)))
        for e in self.vo_dir:
            blocks.append((4, np.concatenate([cols_phi(e.k0), cols_p(e.k0), cols_p(e.k1)])))
        for e in self.vo_rot:
            blocks.append((3, np.concatenate([cols_phi(e.k0), cols_phi(e.k1)])))
        blocks.append((6, np.concatenate([bg, ba])))
        if not self.use_imu:
            for k in range(K):
                blocks.append((3, cols_v(k)))
        elif o.sigma_vz:
            for k in range(K):
                blocks.append((1, cols_v(k)[2:3]))
        m = sum(b[0] for b in blocks)
        S = lil_matrix((m, self.n), dtype=int)
        r0 = 0
        for nr, cols in blocks:
            for r in range(r0, r0 + nr):
                S[r, cols] = 1
            r0 += nr
        return S.tocsr()


class _Result:
    pass


def _color_columns(S):
    """Greedy column grouping: columns in one group share no residual row."""
    S = S.tocsc()
    n = S.shape[1]
    groups = -np.ones(n, int)
    row_used = []  # per group: boolean array of rows
    m = S.shape[0]
    for j in range(n):
        rows = S.indices[S.indptr[j]:S.indptr[j + 1]]
        for g, used in enumerate(row_used):
            if not used[rows].any():
                used[rows] = True
                groups[j] = g
                break
        else:
            used = np.zeros(m, bool)
            used[rows] = True
            row_used.append(used)
            groups[j] = len(row_used) - 1
    return groups


def sparse_fd_jacobian(fun, x, f0, S, groups, h=1e-6):
    from scipy.sparse import csc_matrix
    Sc = S.tocsc()
    data = np.empty(Sc.nnz)
    for g in range(groups.max() + 1):
        cols = np.where(groups == g)[0]
        xp = x.copy()
        step = h * np.maximum(1.0, np.abs(x[cols]))
        xp[cols] += step
        df = fun(xp) - f0
        for c, st in zip(cols, step):
            a, b = Sc.indptr[c], Sc.indptr[c + 1]
            data[a:b] = df[Sc.indices[a:b]] / st
    return csc_matrix((data, Sc.indices, Sc.indptr), shape=Sc.shape)


def levenberg_marquardt(fun, x0, S, max_iter=40, tol=1e-7, verbose=0):
    """Sparse LM with exact (SuperLU) solves of the damped normal equations."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve

    groups = _color_columns(S)
    x = x0.copy()
    f = fun(x)
    cost = 0.5 * f @ f
    lam = 1e-3
    nfev, it, success, msg = 1, 0, False, "max iterations"
    J = None
    for it in range(1, max_iter + 1):
        J = sparse_fd_jacobian(fun, x, f, S, groups)
        nfev += groups.max() + 1
        JtJ = (J.T @ J).tocsc()
        g = J.T @ f
        dg = JtJ.diagonal() + 1e-12
        improved = False
        for _ in range(10):
            A = JtJ + diags(lam * dg)
            dx = -spsolve(A, g)
            xn = x + dx
            fn = fun(xn)
            nfev += 1
            cn = 0.5 * fn @ fn
            if np.isfinite(cn) and cn < cost:
                rel = (cost - cn) / max(cost, 1e-12)
                x, f, cost = xn, fn, cn
                lam = max(lam / 3, 1e-9)
                improved = True
                break
            lam *= 4
        if verbose:
            print(f"  LM it {it:2d} cost {cost:.4f} lambda {lam:.1e}")
        if not improved:
            success, msg = True, "no further decrease"
            break
        if rel < tol or np.linalg.norm(dx) < 1e-9 * (1 + np.linalg.norm(x)):
            success, msg = True, "converged"
            break
    r = _Result()
    r.x, r.cost, r.nfev, r.success, r.message, r.jac, r.nit = x, cost, nfev, success, msg, J, it
    return r


def solve(sess: Session, opt: Options | None = None, init=None, verbose=0):
    opt = opt or Options()
    t0 = time.time()
    init = init or forward_filter(sess, opt)
    prob = Problem(sess, opt, init)
    x0 = prob.x0()
    S = prob.sparsity()
    r0 = prob.residuals(x0)
    assert S.shape[0] == len(r0), (S.shape, len(r0))
    res = levenberg_marquardt(prob.residuals, x0, S, max_iter=opt.max_iter, verbose=verbose)
    R, p, v, bg, ba, mR, mm = prob.unpack(res.x)
    mp = {i: make_T(mR[i], mm[i]) for i in mR}
    split0 = {k: float(np.sqrt(np.mean(r ** 2))) for k, r in prob.residuals(x0, split=True).items()}
    split1 = {k: float(np.sqrt(np.mean(r ** 2))) for k, r in prob.residuals(res.x, split=True).items()}
    out = {
        "R": R, "p": p, "v": v, "bg": bg, "ba": ba, "map": mp, "anchor": prob.anchor,
        "free_ids": prob.free_ids, "status": init["status"], "first_k": prob.first_k,
        "cost0": float(0.5 * (r0 ** 2).sum()), "cost": float(res.cost), "nfev": int(res.nfev), "iterations": int(res.nit),
        "success": bool(res.success), "message": str(res.message), "runtime_s": time.time() - t0,
        "residual_rms_init": split0, "residual_rms_final": split1,
        "n_params": int(prob.n), "n_residuals": int(len(r0)), "n_marker_factors": int(len(prob.obs)),
        "problem": prob, "x": res.x, "jac": res.jac,
    }
    return out


def marker_covariances(sol, scale_by_residual=True):
    """Marginal 6x6 covariance of each free marker pose from (J^T J)^-1."""
    prob = sol["problem"]
    J = sol["jac"]
    H = (J.T @ J).toarray() if hasattr(J, "toarray") else J.T @ J
    H += np.eye(H.shape[0]) * 1e-9
    try:
        C = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        C = np.linalg.pinv(H)
    if scale_by_residual:
        dof = max(prob.residuals(sol["x"]).size - prob.n, 1)
        s2 = max(2 * sol["cost"] / dof, 1e-6)
        C = C * s2
    covs = {}
    for n, i in enumerate(prob.free_ids):
        a = prob.i_m + 6 * n
        covs[i] = C[a:a + 6, a:a + 6]
    pos_cov = {}
    K = prob.K
    for k in range(K):
        a = prob.i_p + 3 * k
        pos_cov[k] = C[a:a + 3, a:a + 3]
    return covs, pos_cov
