"""Compare the stereo models on synthetic scenes with known geometry: python scripts/compare_depth_models.py"""
import sys, tempfile, pathlib, numpy as np, cv2
sys.path.insert(0, "tests")
import test_stereo as T
from robot_pick.perception import stereo_calib as sc
from robot_pick.perception.depth import CREStereo, HitNet, depth_from_disparity
from robot_pick.perception.stereo_depth import board_depth_error

d = pathlib.Path(tempfile.mkdtemp())
board_path = sc.write_board(d / "board.png", T.SQUARE_MM, dpi=150)
board = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
px = int(round(T.SQUARE_MM / 25.4 * 150))
rng = np.random.default_rng(1); Rr, Tr = T._right_pose(); n = 0
for i in range(60):
    if n == 14: break
    R_b = cv2.Rodrigues(rng.uniform(-0.35, 0.35, 3))[0]
    t_b = np.array([rng.uniform(-0.12, 0.02), rng.uniform(-0.08, 0.0), rng.uniform(0.35, 0.55)])
    L = T._render(board, px, px, np.eye(3), np.zeros(3), R_b, t_b, rng); R = T._render(board, px, px, Rr, Tr, R_b, t_b, rng)
    if sc.find_corners(L) is None or sc.find_corners(R) is None: continue
    cv2.imwrite(str(d / f"{n:02d}_L.png"), L); cv2.imwrite(str(d / f"{n:02d}_R.png"), R); n += 1
sc.solve(T.SQUARE_MM, pairs_dir=d, out=d / "s.npz"); rect = sc.Rectifier.load(d / "s.npz")
scenes = {}
for dist in (0.15, 0.25, 0.40):
    # board smaller at close range: shift it so it stays in view
    R_b = cv2.Rodrigues(np.array([0.15, -0.1, 0.05]))[0]
    t_b = np.array([-0.11 * dist / 0.4, -0.075 * dist / 0.4, dist])
    a = T._render(board, px, px, np.eye(3), np.zeros(3), R_b, t_b, np.random.default_rng(7))
    b = T._render(board, px, px, Rr, Tr, R_b, t_b, np.random.default_rng(7))
    scenes[dist] = rect.rectify(a, b)
models = {
    "CREStereo-5 240x320": lambda: CREStereo("240x320"),
    "CREStereo-2 240x320": lambda: CREStereo("240x320", model_dir=sc.ROOT / "models/crestereo_iter2", iters=2),
    "CREStereo-2 360x640": lambda: CREStereo("360x640", model_dir=sc.ROOT / "models/crestereo_iter2", iters=2),
    "HitNet-mb400 240x320": lambda: HitNet("240x320", "middlebury_d400"),
    "HitNet-mb400 480x640": lambda: HitNet("480x640", "middlebury_d400"),
    "HitNet-ft 240x320": lambda: HitNet("240x320", "flyingthings_finalpass_xl"),
}
print(f"{'model':22s} {'ms':>6s}   " + "   ".join(f"@{int(k*100)}cm med/p90 mm" for k in scenes), flush=True)
for name, mk in models.items():
    m = mk(); m.disparity(*scenes[0.25]); cells = []; ts = []
    for dist, (L, R) in scenes.items():
        disp = m.disparity(L, R); ts.append(m.last_ms)
        r = board_depth_error(L, depth_from_disparity(disp, rect.K[0, 0], rect.baseline_m), rect.K, T.SQUARE_MM)
        cells.append("     board lost    " if r is None else f"{r['median_err_mm']:+7.1f} / {r['p90_abs_err_mm']:5.1f}  ")
    print(f"{name:22s} {np.median(ts):6.0f}   " + "   ".join(cells), flush=True)
