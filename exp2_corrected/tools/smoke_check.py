# -*- coding: utf-8 -*-
"""Lightweight, torch-free repository self-check (used by GitHub Actions).

Verifies:
  1. SHA-256 of cached input zip and projector-only weights vs verification.json
  2. split_record.csv counts, episode disjointness, exact-hash disjointness
  3. projected_features.npz consistency with cached input positions
  4. all metrics recomputed from test_predictions.csv vs corrected_metrics.json
"""
import csv, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RES = ROOT / "results"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_keys(a: np.ndarray):
    return [hashlib.sha256(np.ascontiguousarray(r).tobytes()).digest() for r in a]


def main():
    checks = {}
    ver = json.load(open(RES / "verification.json", encoding="utf-8"))
    checks["input_zip_sha256"] = sha256_file(DATA / "原版实验二_输入.zip") == ver["input_zip_sha256"]
    checks["projector_sha256"] = sha256_file(RES / "projector_weights.pt") == ver["projector_only_sha256"]

    zin = zipfile.ZipFile(DATA / "原版实验二_输入.zip")
    assert zin.testzip() is None

    def member(name):
        m = [n for n in zin.namelist() if Path(n).name == name]
        assert len(m) == 1, name
        return zin.read(m[0])

    with np.load(io.BytesIO(member("features.npz"))) as d:
        x = d["features"].copy(); y = d["positions"].copy(); ep = d["episode_ids"].copy()
    with np.load(RES / "projected_features.npz") as d:
        zf = d["features"].copy(); zy = d["positions"].copy(); ze = d["episode_ids"].copy()
    checks["shapes_19614x192"] = bool(x.shape == (19614, 192) and y.shape == (19614, 2) and zf.shape == x.shape)
    checks["projected_positions_equal"] = bool(np.array_equal(zy, y) and np.array_equal(ze, ep))

    rows = list(csv.DictReader(open(RES / "split_record.csv", encoding="utf-8-sig")))
    splits = np.array([r["split"] for r in rows])
    checks["split_rows_19614"] = len(rows) == 19614
    counts = {k: int((splits == k).sum()) for k in ("fit", "val", "test", "excluded")}
    checks["frame_counts"] = counts == {"fit": 11833, "val": 3968, "test": 3427, "excluded": 386}
    ep_sets = {k: set(ep[splits == k].tolist()) for k in ("fit", "val", "test")}
    checks["episode_counts"] = {k: len(v) for k, v in ep_sets.items()} == {"fit": 64, "val": 16, "test": 20}
    checks["episode_overlap_zero"] = all(len(ep_sets[a] & ep_sets[b]) == 0 for a, b in (("fit", "val"), ("fit", "test"), ("val", "test")))

    keys = row_keys(x); pkeys = row_keys(zf)
    for a, b in (("fit", "val"), ("fit", "test"), ("val", "test")):
        ia, ib = np.flatnonzero(splits == a), np.flatnonzero(splits == b)
        checks[f"hash_overlap_{a}_{b}"] = (len({keys[i] for i in ia} & {keys[i] for i in ib}) == 0
                                           and len({pkeys[i] for i in ia} & {pkeys[i] for i in ib}) == 0)
    audit = json.load(open(RES / "split_audit.json", encoding="utf-8"))
    checks["split_audit_counts"] = audit["corrected"]["frame_counts"] == {"fit": 11833, "val": 3968, "test": 3427}

    metrics = json.load(open(RES / "corrected_metrics.json", encoding="utf-8"))
    tp = list(csv.DictReader(open(RES / "test_predictions.csv", encoding="utf-8-sig")))
    ids = np.array([int(r["row_index"]) for r in tp])
    test_idx = np.flatnonzero(splits == "test")
    checks["predictions_rows_3427"] = len(tp) == 3427 and np.array_equal(ids, test_idx)
    yt = np.array([[float(r["true_x"]), float(r["true_y"])] for r in tp])
    checks["test_labels_equal"] = bool(np.allclose(yt, y[ids], rtol=0, atol=0))

    dev = np.sort(np.concatenate([np.flatnonzero(splits == "fit"), np.flatnonzero(splits == "val")]))
    ys = y[dev].std(0)
    max_diff = 0.0
    for name in ("Mean", "Linear", "Ridge", "MLP"):
        p = np.array([[float(r[f"{name}_x"]), float(r[f"{name}_y"])] for r in tp])
        e = p - yt
        m = {
            "mse_pixel": float(np.mean(e ** 2)),
            "rmse_pixel": float(np.sqrt(np.mean(e ** 2))),
            "mse_standardized": float(np.mean((e / ys) ** 2)),
        }
        if name != "Mean":
            m["pearson_r_flat"] = float(np.corrcoef(yt.ravel(), p.ravel())[0, 1])
            m["pearson_r_x"] = float(np.corrcoef(yt[:, 0], p[:, 0])[0, 1])
            m["pearson_r_y"] = float(np.corrcoef(yt[:, 1], p[:, 1])[0, 1])
        for k, v in m.items():
            max_diff = max(max_diff, abs(v - float(metrics["scores"][name][k])))
    checks["metrics_recompute_maxdiff_lt_1e-12"] = max_diff < 1e-12

    failed = [k for k, v in checks.items() if not v]
    for k, v in checks.items():
        print(("PASS" if v else "FAIL"), k)
    print(json.dumps({"passed": len(checks) - len(failed), "total": len(checks), "max_metric_diff": max_diff}, ensure_ascii=False))
    if failed:
        print("FAILED:", failed)
        sys.exit(1)


if __name__ == "__main__":
    main()
