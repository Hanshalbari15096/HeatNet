"""Phase 4 verification: graph tensor contract, leakage-free splits, train scaler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from heatnet.config import load_config
from heatnet.graph_build import (
    CONTINUOUS_NODE_FEATURES,
    CaseGraph,
    GraphBuildError,
    build_case_graph,
    load_case_graph,
    read_case_ids,
    write_graphs_h5,
)
from heatnet.geometry import build_geometry
from heatnet.meshing import generate_mesh
from heatnet.scaler import ScalerError, fit_scaler, read_scaler, transform_graph, write_scaler
from heatnet.sampling import (
    REFERENCE_FAMILY,
    SELECTION_MAIN,
    SELECTION_TEST_HIGH_FLUX,
    SELECTION_TEST_UNSEEN,
)
from heatnet.splits import SplitError, make_splits, read_splits, validate_splits, write_splits

PARAMS: dict[str, float] = {
    "fin_height_mm": 12.0,
    "fin_thickness_mm": 2.0,
    "fin_spacing_mm": 4.0,
    "n_fins": 6,
    "inlet_velocity_mps": 1.5,
    "heat_flux_w_m2": 4000.0,
    "inlet_temp_k": 300.0,
}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def solved_case(tmp_path_factory, cfg) -> Path:
    """One fully solved case (mesh + synthetic CHT fields) for graph tests."""
    from heatnet.fvm import run_synthetic_case

    case_dir = tmp_path_factory.mktemp("graph_case") / "hn-graph-0001"
    msh = case_dir / "mesh" / "heatnet.msh"
    msh.parent.mkdir(parents=True)
    geometry = build_geometry(PARAMS, cfg, family=REFERENCE_FAMILY)
    generate_mesh(geometry, cfg.meshing, msh, element_size_mm=5.0, interface_refinement_mm=2.5)
    row = {k: str(v) for k, v in PARAMS.items()}
    row.update({"case_id": "hn-graph-0001", "geometry_family": REFERENCE_FAMILY})
    run_synthetic_case(case_dir, cfg, row)
    row["selection_group"] = SELECTION_MAIN
    case_dir_row = case_dir / "row.json"
    case_dir_row.write_text(json.dumps(row))
    return case_dir


# --------------------------------------------------------------------------------------
# Graph tensor contract
# --------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def graph(cfg, solved_case):
    row = json.loads((solved_case / "row.json").read_text())
    return build_case_graph(cfg, solved_case, row)


def test_graph_shapes_match_contract(cfg, graph):
    n = graph.n_nodes
    assert graph.x.shape == (n, len(cfg.graph.node_features))
    assert graph.y.shape == (n, 1)
    assert graph.u_aux.shape == (n, 2)
    assert graph.edge_index.shape[0] == 2
    assert graph.edge_attr.shape == (graph.n_edges, 4)
    assert graph.t_max.shape == (1,)
    assert graph.hot_spot_index.shape == (1,)


def test_graph_tensors_finite(graph):
    for name in ("x", "edge_index", "edge_attr", "y", "u_aux", "t_max"):
        assert np.isfinite(getattr(graph, name)).all(), name


def test_graph_edges_bidirectional_and_interface_present(graph):
    src, dst = graph.edge_index
    pairs = set(zip(src.tolist(), dst.tolist()))
    # every directed edge has its reverse (undirected contract)
    for u, v in list(pairs)[:500]:
        assert (v, u) in pairs
    # interface flag symmetric across directions
    n_half = graph.n_edges // 2
    assert np.array_equal(graph.edge_attr[:n_half, 3], graph.edge_attr[n_half:, 3])
    assert graph.edge_attr[:, 3].sum() > 0  # non-empty interface mask
    # dx, dy flip sign on the reverse edge; distance/is_interface do not
    assert np.allclose(graph.edge_attr[:n_half, 0], -graph.edge_attr[n_half:, 0])
    assert np.allclose(graph.edge_attr[:n_half, 2], graph.edge_attr[n_half:, 2])


def test_graph_targets_physically_consistent(graph):
    t = graph.y[:, 0]
    assert t.min() >= 250.0 and t.max() <= 600.0
    assert graph.t_max[0] == pytest.approx(t.max(), abs=1e-4)
    assert int(graph.hot_spot_index[0]) == int(np.argmax(t))
    # velocity zero in solid cells, nonzero somewhere in fluid
    solid = graph.x[:, list(load_config().graph.node_features).index("is_solid")] > 0.5
    assert np.allclose(graph.u_aux[solid], 0.0)
    assert np.linalg.norm(graph.u_aux[~solid]) > 0.0


def test_graph_boundary_flags(cfg, graph):
    names = list(cfg.graph.node_features)
    inlet = graph.x[:, names.index("is_inlet")]
    base = graph.x[:, names.index("is_heated_base")]
    assert inlet.sum() >= 1 and base.sum() >= 1
    # flags are binary
    for flag in ("is_inlet", "is_heated_base", "is_wall", "is_solid", "is_fluid"):
        col = graph.x[:, names.index(flag)]
        assert set(np.unique(col)).issubset({0.0, 1.0}), flag


def test_graph_feature_order_follows_config(cfg, graph):
    assert list(CONTINUOUS_NODE_FEATURES)  # sanity
    names = cfg.graph.node_features
    # x/y columns are the centroid in mm for this known geometry (L=160, H=60)
    ix, iy = names.index("x"), names.index("y")
    assert 0.0 < graph.x[:, ix].min() < graph.x[:, ix].max() < 160.0
    assert 0.0 < graph.x[:, iy].min() < graph.x[:, iy].max() < 60.0
    # k column carries both materials
    ik = names.index("k")
    ks = set(np.unique(graph.x[:, ik]).tolist())
    assert len(ks) == 2


def test_graph_rejects_missing_case(tmp_path, cfg):
    row = {"case_id": "nope"}
    with pytest.raises(GraphBuildError, match="missing"):
        build_case_graph(cfg, tmp_path, row)


def test_hdf5_roundtrip(cfg, graph, tmp_path):
    path = write_graphs_h5([graph], tmp_path / "graphs.h5", cfg)
    assert read_case_ids(path) == [graph.case_id]
    back = load_case_graph(path, graph.case_id)
    assert np.allclose(back.x, graph.x)
    assert np.array_equal(back.edge_index, graph.edge_index)
    assert np.allclose(back.y, graph.y)
    assert back.meta["geometry_family"] == REFERENCE_FAMILY


# --------------------------------------------------------------------------------------
# Leakage-free splits
# --------------------------------------------------------------------------------------
def _manifest_rows(n_main: int = 200, n_unseen: int = 25, n_high: int = 25) -> list[dict]:
    """Fabricate a manifest-like row list mirroring the sampling design."""
    families = ["variable_height_fins", "mixed_width_fins", "asymmetric_spacing"]
    rows = []
    for i in range(n_main):
        rows.append(_row(f"hn-m-{i:04d}", REFERENCE_FAMILY, SELECTION_MAIN))
    for i in range(n_unseen):
        rows.append(_row(f"hn-u-{i:04d}", families[i % 3], SELECTION_TEST_UNSEEN))
    for i in range(n_high):
        rows.append(
            _row(
                f"hn-h-{i:04d}",
                REFERENCE_FAMILY,
                SELECTION_TEST_HIGH_FLUX,
                heat_flux_w_m2="18000.0",  # inside the reserved top-20% band
            )
        )
    return rows


def _row(case_id: str, family: str, group: str, **over) -> dict:
    row = {
        "case_id": case_id,
        "geometry_family": family,
        "selection_group": group,
        "status": "solved",
        "qa_status": "pass",
        "heat_flux_w_m2": "5000.0",
        "n_fins": "6",
    }
    row.update(over)
    return row


def test_splits_counts_and_determinism(cfg):
    rows = _manifest_rows()
    a = make_splits(cfg, rows)
    b = make_splits(cfg, rows)
    assert a["train"] == b["train"] and a["val"] == b["val"] and a["test"] == b["test"]
    assert {k: len(v) for k, v in a.items() if k != "meta"} == {"train": 175, "val": 25, "test": 50}
    assert a["meta"]["config_hash"] == cfg.config_hash()


def test_splits_disjoint_and_complete(cfg):
    rows = _manifest_rows()
    s = make_splits(cfg, rows)
    all_ids = s["train"] + s["val"] + s["test"]
    assert len(all_ids) == len(set(all_ids)) == 250
    assert set(all_ids) == {r["case_id"] for r in rows}


def test_splits_reserve_ood_axes_for_test(cfg):
    rows = _manifest_rows()
    s = make_splits(cfg, rows)
    by_id = {r["case_id"]: r for r in rows}
    unseen = set(cfg.splits.unseen_geometry_families)
    # unseen families only in test
    assert not (unseen & {by_id[c]["geometry_family"] for c in s["train"]})
    assert not (unseen & {by_id[c]["geometry_family"] for c in s["val"]})
    assert unseen & {by_id[c]["geometry_family"] for c in s["test"]}
    # reserved selection groups only in test
    test_groups = {by_id[c]["selection_group"] for c in s["test"]}
    assert SELECTION_TEST_UNSEEN in test_groups and SELECTION_TEST_HIGH_FLUX in test_groups
    for cid in s["train"] + s["val"]:
        assert by_id[cid]["selection_group"] == SELECTION_MAIN
    # test covers the reserved high-flux band (top 20% of 1000..20000 -> >=16200)
    band = [c for c in s["test"] if float(by_id[c]["heat_flux_w_m2"]) >= 16200.0]
    assert band, "no high-flux band cases in test"


def test_splits_exclude_failed_cases(cfg):
    rows = _manifest_rows()
    rows[0]["status"] = "failed"
    rows[0]["qa_status"] = "fail"
    s = make_splits(cfg, rows)
    assert rows[0]["case_id"] not in s["train"] + s["val"] + s["test"]
    counts = {k: len(v) for k, v in s.items() if k != "meta"}
    assert counts == cfg.splits.counts(249)  # floor semantics: 174 / 24 / 51
    assert sum(counts.values()) == 249


def test_splits_detect_family_leakage(cfg):
    rows = _manifest_rows()
    s = make_splits(cfg, rows)
    bad = json.loads(json.dumps(s))
    # inject an unseen-family case into train
    unseen_row = next(r for r in rows if r["selection_group"] == SELECTION_TEST_UNSEEN)
    bad["train"][0] = unseen_row["case_id"]
    with pytest.raises(SplitError, match="leaked|unknown|counts|reserved|multiple splits"):
        validate_splits(bad, rows, cfg)


def test_splits_detect_duplicate_case(cfg):
    rows = _manifest_rows()
    s = make_splits(cfg, rows)
    bad = dict(s)
    bad = {**bad, "val": list(bad["val"])}
    bad["val"][0] = bad["train"][0]
    with pytest.raises(SplitError, match="multiple splits"):
        validate_splits(bad, rows, cfg)


def test_splits_survive_quarantine_shortfall(cfg):
    """Fewer reserved cases than nominal: test refills from main, counts exact."""
    rows = _manifest_rows()
    # quarantine 10 high-flux reserved cases
    for r in rows:
        if r["selection_group"] == SELECTION_TEST_HIGH_FLUX and r["case_id"].endswith(("0", "1", "2", "3", "4")):
            r["status"] = "failed"
            r["qa_status"] = "fail"
    s = make_splits(cfg, rows)
    counts = {k: len(v) for k, v in s.items() if k != "meta"}
    n_ok = sum(1 for r in rows if r["status"] == "solved")
    assert n_ok == 235  # 15 reserved high-flux cases quarantined
    assert sum(counts.values()) == n_ok
    assert counts == cfg.splits.counts(n_ok)
    # reserved shortfall was refilled from the main pool: test keeps its ratio
    assert counts["test"] == int(n_ok * cfg.splits.test) or counts["test"] >= int(n_ok * cfg.splits.test)


def test_splits_roundtrip(tmp_path, cfg):
    rows = _manifest_rows()
    s = make_splits(cfg, rows)
    path = write_splits(s, tmp_path / "splits.json")
    back = read_splits(path)
    assert back["train"] == s["train"]
    assert back["meta"]["seed"] == cfg.seed


# --------------------------------------------------------------------------------------
# Scaler isolation (train only)
# --------------------------------------------------------------------------------------
def _fake_graph(case_id: str, offset: float) -> CaseGraph:
    n, f = 10, 15
    x = np.full((n, f), 300.0 + offset, dtype=np.float32)
    return CaseGraph(
        case_id=case_id,
        x=x,
        edge_index=np.zeros((2, 4), dtype=np.int64),
        edge_attr=np.zeros((4, 4), dtype=np.float32),
        y=np.full((n, 1), 310.0, dtype=np.float32),
        u_aux=np.zeros((n, 2), dtype=np.float32),
        t_max=np.array([310.0], dtype=np.float32),
        hot_spot_index=np.array([0], dtype=np.int64),
        meta={"geometry_family": REFERENCE_FAMILY},
    )


def test_scaler_fit_uses_train_only_stats(cfg):
    train = [_fake_graph("a", 0.0), _fake_graph("b", 100.0)]
    scaler = fit_scaler(cfg, train)
    assert scaler["fitted_on"] == "train"
    assert scaler["n_train_cases"] == 2
    names = cfg.graph.node_features
    x_stat = scaler["features"]["x"]
    # mean of the two constant columns: 300 and 400 -> 350
    assert x_stat["mean"] == pytest.approx(350.0, rel=1e-5)


def test_scaler_transform_only_continuous(cfg):
    train = [_fake_graph("a", 0.0)]
    scaler = fit_scaler(cfg, train)
    g = _fake_graph("c", 0.0)
    # mark one column binary-ish: is_solid stays untouched by design (not continuous)
    out = transform_graph(g, scaler, cfg.graph.node_features)
    names = list(cfg.graph.node_features)
    j_x = names.index("x")
    assert out.x[:, j_x] == pytest.approx(0.0, abs=1e-5)  # z-scored to 0 (std fallback)
    j_solid = names.index("is_solid")
    assert np.array_equal(out.x[:, j_solid], g.x[:, j_solid])  # untouched
    assert np.array_equal(out.y, g.y)  # targets stay physical (K)
    assert out.case_id == g.case_id


def test_scaler_roundtrip_and_isolation_guard(tmp_path, cfg):
    scaler = fit_scaler(cfg, [_fake_graph("a", 0.0)])
    path = write_scaler(scaler, tmp_path / "scaler.json")
    back = read_scaler(path)
    assert back["fitted_on"] == "train"
    # refuse a scaler that was not fitted on train
    bad = json.loads(path.read_text())
    bad["fitted_on"] = "test"
    path.write_text(json.dumps(bad))
    with pytest.raises(ScalerError, match="train"):
        read_scaler(path)
    with pytest.raises(ScalerError, match="not found"):
        read_scaler(tmp_path / "missing.json")
