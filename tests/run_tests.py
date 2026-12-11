"""Self-contained regression tests (no pytest needed).

    python tests/run_tests.py
"""
import json
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vislam.geometry import exp_so3, inv_T, log_so3, make_T, gravity_aligned_frame  # noqa: E402

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def se3_inverse_and_gravity_frame():
    T = make_T(exp_so3(np.array([0.3, -0.2, 1.1])), [1, 2, 3])
    assert np.allclose(T @ inv_T(T), np.eye(4), atol=1e-12)
    R = gravity_aligned_frame(np.array([0.1, -9.7, 0.4]), np.array([1.0, 0, 0]))
    up = R @ -np.array([0.1, -9.7, 0.4])
    assert np.allclose(up / np.linalg.norm(up), [0, 0, 1], atol=1e-9)


@test
def pnp_roundtrip():
    import cv2
    from vislam.aruco_frontend import marker_object_points, solve_marker_pose
    K = np.array([[733.0, 0, 239], [0, 735, 412], [0, 0, 1]])
    T = make_T(exp_so3(np.array([0.2, 2.9, 0.1])), [0.05, -0.1, 0.8])
    rv, _ = cv2.Rodrigues(T[:3, :3])
    uv, _ = cv2.projectPoints(marker_object_points(0.16), rv, T[:3, 3], K, np.zeros(5))
    rvec, tvec, err, amb = solve_marker_pose(uv.reshape(4, 2), K, np.zeros(5), 0.16)
    assert np.linalg.norm(tvec - T[:3, 3]) < 1e-4 and err < 1e-3


@test
def preintegration_constant_motion():
    from vislam.dataio import ImuData
    from vislam.imu import preintegrate
    t = np.arange(0, 2, 0.0025)
    w = np.tile([0, 0, 0.5], (len(t), 1))
    a = np.tile([0.2, 0, 0], (len(t), 1))          # constant body-frame acceleration
    imu = ImuData(t=t, gyro=w, acc=a + [0, 0, 9.81], linacc=a)
    pre = preintegrate(imu, np.array([0.1, 1.1]), 0.0)
    assert abs(np.linalg.norm(log_so3(pre.dR[0])) - 0.5) < 1e-6
    # analytic: v = int R(t) a dt with R = Rz(0.5 t)
    s = np.linspace(0, 1, 20001)
    trap = getattr(np, "trapezoid", None) or np.trapz
    v = trap(np.stack([0.2 * np.cos(0.5 * s), 0.2 * np.sin(0.5 * s), 0 * s], 1), s, axis=0)
    assert np.linalg.norm(pre.dv[0] - v) < 1e-5


@test
def slam_on_simulated_loop():
    from vislam.simulation import simulate, run_methods
    sess, gt = simulate(kind="loop", seed=3)
    m, *_ = run_methods(sess, gt)
    assert m["vislam"]["ate_rmse_m"] < 0.3, m["vislam"]
    assert m["vislam"]["ate_rmse_m"] < m["imu_only"]["ate_rmse_m"]
    assert m["vislam"]["ate_rmse_m"] < m["filter"]["ate_rmse_m"]
    assert m["vislam"]["marker_pos_rmse_m"] < 0.35


@test
def map_persistence_digest():
    from vislam.mapio import load_map, save_map
    m = {"schema_version": 3, "anchor_id": 0, "marker_length_m": 0.16, "dictionary": "DICT_4X4_50",
         "markers": {"0": {"T_W_M": np.eye(4).tolist()}, "3": {"T_W_M": make_T(exp_so3(np.array([0, 0, 1.0])), [1, 2, 0]).tolist()}}}
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "map.json"
        save_map(m, p)
        _, T = load_map(p)
        assert set(T) == {0, 3}
        j = json.loads(p.read_text())
        j["markers"]["3"]["T_W_M"][0][3] = 5.0
        p.write_text(json.dumps(j))
        try:
            load_map(p)
            raise AssertionError("tampered map was accepted")
        except ValueError:
            pass


@test
def relocalisation_rejects_outlier():
    from vislam.relocalize import relocalize_frame
    T_WC = make_T(exp_so3(np.array([0, 0.3, 0])), [1, 1, 1.4])
    mp, obs = {}, []
    for i, off in enumerate([[0, 0, 2], [0.5, 0, 2], [-0.5, 0.1, 2]]):
        T_CM = make_T(np.eye(3), off)
        mp[i] = T_WC @ T_CM
        obs.append(dict(id=i, R=T_CM[:3, :3], t=np.array(off, float)))
    mp[2] = mp[2] @ make_T(np.eye(3), [0.6, 0, 0])   # corrupt one map entry
    r = relocalize_frame(obs, mp)
    assert r["inliers"] == 2 and np.linalg.norm(r["T"][:3, 3] - T_WC[:3, 3]) < 1e-9


@test
def structural_consistency_box_room():
    from vislam.evaluation import structural_consistency
    from vislam.simulation import room_markers
    s = structural_consistency(room_markers())
    assert s["mean_orthogonality_dev_deg"] < 1e-6 and len(s["walls"]) == 4


@test
def real_results_present_and_consistent():
    result_files = sorted((ROOT / "results").glob("*/results.json"))
    if not result_files:
        print("   (skipped: add a dataset and run the pipeline first)")
        return
    r = json.loads(result_files[0].read_text())
    assert len(r["markers"]) == 7 and r["solver"]["success"]
    m = r["metrics"]
    assert m["vislam"]["vs_marker_reference"]["pos_rmse_m"] < m["imu_only"]["vs_marker_reference"]["pos_rmse_m"]


@test
def web_api():
    try:
        import flask  # noqa: F401
    except ImportError:
        print("   (skipped: install requirements.txt to test the Flask API)")
        return
    sys.path.insert(0, str(ROOT / "webapp"))
    import server
    c = server.app.test_client()
    assert c.get("/").status_code == 200
    d = c.get("/api/datasets").get_json()
    assert isinstance(d, list)  # public repository intentionally contains no private recordings
    assert c.get("/api/results/..%2Fsecret").status_code in (400, 404)
    benchmark = c.get("/api/benchmark")
    assert benchmark.status_code == 200
    assert isinstance(benchmark.get_json(), dict)


if __name__ == "__main__":
    ok = 0
    for fn in TESTS:
        t0 = time.time()
        try:
            fn()
            ok += 1
            print(f"PASS  {fn.__name__}  ({time.time() - t0:.1f} s)")
        except Exception:
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{ok}/{len(TESTS)} tests passed")
    sys.exit(0 if ok == len(TESTS) else 1)
