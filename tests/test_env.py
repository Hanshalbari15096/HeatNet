"""Unit tests for the Gate 1 environment helper functions (no network, no containers)."""

from __future__ import annotations

from pathlib import Path

from heatnet import env
from heatnet.env import FAIL, PASS, WARN, CheckResult, _parse_kv, artifact_dirs_writable, check_packages


def test_parse_kv_reads_probe_output():
    out = (
        "FOAM_VERSION=2512\n"
        "FOAM_DIR=/opt/openfoam2512\n"
        "BIN_BLOCKMESH=/opt/openfoam2512/platforms/linux64GccDPInt32Opt/bin/blockMesh\n"
        "BIN_CHT=missing\n"
        "BLOCKMESH_HELP: =========   |\n"
    )
    kv = _parse_kv(out)
    assert kv["FOAM_VERSION"] == "2512"
    assert kv["BIN_CHT"] == "missing"
    assert "BLOCKMESH_HELP:" not in " ".join(kv.keys())


def test_missing_package_is_reported_as_fail():
    results = check_packages([("heatnet-package-that-does-not-exist", "heatnet_package_that_does_not_exist", "0.1")])
    assert len(results) == 1
    assert results[0].status == FAIL
    assert "not installed" in results[0].detail or "import failed" in results[0].detail
    assert "pip install" in results[0].hint


def test_present_package_passes_and_old_version_fails():
    ok = check_packages([("pytest", "pytest", "1.0")])
    assert ok[0].status == PASS
    too_new = check_packages([("pytest", "pytest", "999.0")])
    assert too_new[0].status == FAIL
    assert "required" in too_new[0].detail


def test_check_python_returns_known_status():
    r = env.check_python()
    assert isinstance(r, CheckResult)
    assert r.status in (PASS, WARN, FAIL)
    assert r.to_dict()["name"] == "Python"


def test_artifact_dirs_are_created_and_writable(tmp_path: Path):
    results = artifact_dirs_writable({"reports": tmp_path / "a" / "reports", "graphs": tmp_path / "b"})
    assert all(r.status == PASS for r in results)
    assert (tmp_path / "a" / "reports").is_dir()
    assert not (tmp_path / "a" / "reports" / ".write_probe").exists()


def test_git_commit_outside_repo_is_uncommitted(tmp_path: Path):
    assert env.git_commit(tmp_path) == "uncommitted"


def test_host_user_args_map_container_user_to_host_uid():
    """Regression: docker-run must not create root-owned files in /case.

    Root-owned outputs from the meshing container made every Phase-3 host
    write into the case dirs fail with PermissionError on the first live
    OpenFOAM pilot.
    """
    import os

    from heatnet.openfoam import host_user_args

    args = host_user_args()
    if hasattr(os, "getuid"):
        assert args[0] == "--user"
        assert args[1] == f"{os.getuid()}:{os.getgid()}"
        assert args[2:] == ["-e", "HOME=/tmp"]
    else:  # Windows: Docker Desktop handles ownership, mapping is a no-op
        assert args == []
