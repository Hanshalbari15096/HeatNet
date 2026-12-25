"""Environment probes for Gate 1 (spec/04-commands-and-skills.md).

Pure helper functions so they can be unit tested without touching the network
or spawning containers.
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from packaging.version import InvalidVersion, Version

PASS = "PASS"
WARN = "WARN"
FAIL = "FAIL"
SKIP = "SKIP"

# Locally extracted shared libraries for no-root sandboxes (see ensure_local_libs).
_LOCAL_LIB_DIRS: tuple[Path, ...] = (
    Path.home() / ".local-libs" / "extracted" / "usr" / "lib" / "x86_64-linux-gnu",
    Path.home() / ".local-libs" / "extracted" / "usr" / "lib",
    Path.home() / ".local-libs" / "lib",
)
# libGLU.so.1 (gmsh wheel dependency) needs libOpenGL.so.0 first when neither
# is present system-wide; load order is dependency -> dependent.
_PRELOAD_SONAMES: tuple[str, ...] = ("libOpenGL.so.0", "libGLU.so.1")
_local_libs_ready = False


def ensure_local_libs() -> list[str]:
    """Expose locally extracted shared libraries to subsequently imported modules.

    Some CI/sandbox hosts lack system packages such as ``libGLU.so.1`` that the
    gmsh wheel links against, and there is no root to apt-install them.  When
    the libraries have been extracted under ``~/.local-libs`` (e.g. via
    ``dpkg-deb -x``), this helper:

    1. preloads them with ``ctypes.CDLL(..., RTLD_GLOBAL)`` using absolute
       paths — glibc caches ``LD_LIBRARY_PATH`` for the *current* process at
       startup, so this in-memory SONAME registration is what actually fixes
       ``import gmsh``; and
    2. prepends the directories to ``LD_LIBRARY_PATH`` so *child processes*
       (gmsh CLI, OpenFOAM tools) resolve them too.

    No-op when the directories do not exist (normal machines).  Idempotent.
    Returns the list of local lib dirs found.
    """
    global _local_libs_ready
    existing = [str(p) for p in _LOCAL_LIB_DIRS if p.is_dir()]
    if existing and not _local_libs_ready:
        current = os.environ.get("LD_LIBRARY_PATH", "")
        parts = [p for p in current.split(":") if p]
        os.environ["LD_LIBRARY_PATH"] = ":".join(existing + [p for p in parts if p not in existing])
        for libdir in _LOCAL_LIB_DIRS:
            if not libdir.is_dir():
                continue
            for soname in _PRELOAD_SONAMES:
                candidate = libdir / soname
                if candidate.is_file():
                    try:
                        ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass  # wrong arch / unsatisfied deps; importer reports
        _local_libs_ready = True
    return existing

# (pip distribution, import name, minimum version)
REQUIRED_PACKAGES: tuple[tuple[str, str, str], ...] = (
    ("numpy", "numpy", "2.0"),
    ("scipy", "scipy", "1.11"),
    ("pandas", "pandas", "2.0"),
    ("PyYAML", "yaml", "6.0"),
    ("pydantic", "pydantic", "2.5"),
    ("torch", "torch", "2.2"),
    ("torch-geometric", "torch_geometric", "2.5"),
    ("h5py", "h5py", "3.10"),
    ("gmsh", "gmsh", "4.12"),
    ("meshio", "meshio", "5.3"),
    ("matplotlib", "matplotlib", "3.8"),
    ("plotly", "plotly", "5.20"),
    ("streamlit", "streamlit", "1.35"),
    ("pytest", "pytest", "8.0"),
    ("packaging", "packaging", "23.0"),
)

# Shell probe executed inside the OpenFOAM container. Prints KEY=VALUE lines.
OPENFOAM_PROBE_SH = r"""
for f in /opt/openfoam*/etc/bashrc /usr/lib/openfoam/openfoam*/etc/bashrc /usr/lib/openfoam/etc/bashrc; do
  if [ -f "$f" ]; then . "$f"; break; fi
done
echo "FOAM_VERSION=${WM_PROJECT_VERSION:-unknown}"
echo "FOAM_DIR=${WM_PROJECT_DIR:-unknown}"
echo "BIN_BLOCKMESH=$(command -v blockMesh || echo missing)"
echo "BIN_CHT=$(command -v chtMultiRegionSimpleFoam || echo missing)"
echo "BIN_FOAMMULTIRUN=$(command -v foamMultiRun || echo missing)"
echo "BIN_FOAMRUN=$(command -v foamRun || echo missing)"
echo "BIN_CHECKMESH=$(command -v checkMesh || echo missing)"
if command -v blockMesh >/dev/null 2>&1; then
  blockMesh -help 2>&1 | head -n 4 | sed 's/^/BLOCKMESH_HELP: /'
fi
"""


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    hint: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def run_cmd(args: Sequence[str], timeout: int = 120, cwd: str | Path | None = None) -> tuple[int, str, str]:
    """Run a command, returning (returncode, stdout, stderr). Never raises on failure."""
    try:
        proc = subprocess.run(
            list(args),
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            cwd=str(cwd) if cwd is not None else None,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"executable not found: {args[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"timed out after {timeout}s: {' '.join(args)}"
    except OSError as exc:  # pragma: no cover - platform specific
        return 1, "", str(exc)


def check_python() -> CheckResult:
    info = sys.version_info
    version = f"{info.major}.{info.minor}.{info.micro}"
    if info < (3, 10):
        return CheckResult("Python", FAIL, f"{version} at {sys.executable}", "Install Python >= 3.10.")
    if info >= (3, 14):
        return CheckResult(
            "Python",
            WARN,
            f"{version} at {sys.executable} (3.14 works; 3.11-3.13 is the best-supported range for PyTorch/PyG)",
        )
    return CheckResult("Python", PASS, f"{version} at {sys.executable}")


def _version_tuple(text: str) -> Version | None:
    try:
        return Version(text)
    except InvalidVersion:
        return None


def check_packages(requirements: Sequence[tuple[str, str, str]] = REQUIRED_PACKAGES) -> list[CheckResult]:
    ensure_local_libs()  # gmsh may need locally extracted libGLU/libOpenGL
    results: list[CheckResult] = []
    for dist, import_name, minimum in requirements:
        try:
            installed = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            results.append(
                CheckResult(f"pkg:{dist}", FAIL, "not installed", f"python -m pip install '{dist}>={minimum}'")
            )
            continue
        try:
            with warnings.catch_warnings():
                # Python 3.14 + torch emits a benign torch.jit.script FutureWarning on import.
                warnings.simplefilter("ignore", FutureWarning)
                importlib.import_module(import_name)
        except Exception as exc:  # noqa: BLE001 - report any import failure
            results.append(CheckResult(f"pkg:{dist}", FAIL, f"import failed: {type(exc).__name__}: {exc}", "Reinstall the package."))
            continue
        parsed, min_parsed = _version_tuple(installed), _version_tuple(minimum)
        if parsed is not None and min_parsed is not None and parsed < min_parsed:
            results.append(
                CheckResult(f"pkg:{dist}", FAIL, f"{installed} < required {minimum}", f"python -m pip install -U '{dist}>={minimum}'")
            )
        else:
            results.append(CheckResult(f"pkg:{dist}", PASS, installed))
    return results


def _parse_kv(stdout: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in stdout.splitlines():
        if "=" in line and not line.startswith("BLOCKMESH_HELP:"):
            k, _, v = line.partition("=")
            data[k.strip()] = v.strip()
    return data


def probe_docker_openfoam(image: str, solver: str, timeout: int = 180) -> list[CheckResult]:
    """Check the Docker daemon, the image, and that the solver CLI responds."""
    results: list[CheckResult] = []
    docker = shutil.which("docker")
    if docker is None:
        return [
            CheckResult(
                "OpenFOAM",
                FAIL,
                "no native OpenFOAM on PATH and Docker CLI not found",
                "Install Docker Desktop (Windows) or OpenFOAM natively, then re-run.",
            )
        ]

    rc, out, err = run_cmd([docker, "version", "--format", "{{.Server.Version}}"], timeout=30)
    if rc != 0:
        return [
            CheckResult("Docker daemon", FAIL, (err or out).strip()[:200], "Start Docker Desktop and re-run.")
        ]
    results.append(CheckResult("Docker daemon", PASS, f"server {out.strip()}"))

    rc, out, err = run_cmd([docker, "image", "inspect", image, "--format", "{{.Id}}"], timeout=30)
    if rc != 0:
        results.append(
            CheckResult(
                "OpenFOAM image",
                FAIL,
                f"{image} not present locally",
                f"docker pull {image}",
            )
        )
        return results
    results.append(CheckResult("OpenFOAM image", PASS, f"{image} ({out.strip()[:19]})"))

    rc, out, err = run_cmd(
        [docker, "run", "--rm", "--entrypoint", "bash", image, "-c", OPENFOAM_PROBE_SH],
        timeout=timeout,
    )
    if rc != 0:
        results.append(
            CheckResult(
                "OpenFOAM CLI",
                FAIL,
                f"probe failed (rc={rc}): {(err or out).strip()[:200]}",
                "Check that the image entrypoint allows `bash -c`.",
            )
        )
        return results

    kv = _parse_kv(out)
    version = kv.get("FOAM_VERSION", "unknown")
    has_block_mesh = kv.get("BIN_BLOCKMESH", "missing") != "missing"
    has_check_mesh = kv.get("BIN_CHECKMESH", "missing") != "missing"
    help_ok = "Usage:" in out or "blockMesh" in out

    if has_block_mesh and "BLOCKMESH_HELP:" in out:
        results.append(
            CheckResult(
                "OpenFOAM CLI",
                PASS,
                f"OpenFOAM {version}; blockMesh, checkMesh respond"
                if has_check_mesh
                else f"OpenFOAM {version}; blockMesh responds",
            )
        )
    else:
        results.append(
            CheckResult(
                "OpenFOAM CLI",
                FAIL,
                f"blockMesh help did not respond (has_block_mesh={has_block_mesh}, help_ok={help_ok})",
                "Image may be missing utilities or environment sourcing; inspect manually.",
            )
        )

    # Solver availability: accept the configured solver, else list what this version ships.
    solver_bin = {
        "chtMultiRegionSimpleFoam": "BIN_CHT",
        "foamMultiRun": "BIN_FOAMMULTIRUN",
        "foamRun": "BIN_FOAMRUN",
    }.get(solver, "")
    available = {
        "chtMultiRegionSimpleFoam": kv.get("BIN_CHT", "missing") != "missing",
        "foamMultiRun": kv.get("BIN_FOAMMULTIRUN", "missing") != "missing",
        "foamRun": kv.get("BIN_FOAMRUN", "missing") != "missing",
    }
    if solver_bin and kv.get(solver_bin, "missing") != "missing":
        results.append(CheckResult("CFD solver", PASS, f"{solver} available in image"))
    else:
        found = [name for name, ok in available.items() if ok] or ["none"]
        results.append(
            CheckResult(
                "CFD solver",
                FAIL,
                f"configured solver '{solver}' not found in image (available: {', '.join(found)})",
                "Set cfd.solver in configs/default.yaml to a solver shipped by this image "
                "(OpenFOAM >= v11 uses foamMultiRun for multi-region CHT).",
            )
        )
    return results


def check_openfoam(image: str, solver: str, timeout: int = 180) -> list[CheckResult]:
    """Native binaries take priority; otherwise probe Docker."""
    native_utils = shutil.which("blockMesh")
    native_solver = shutil.which(solver)
    native_env = shutil.which("foamVersion") or shutil.which("foamEtcFile")
    if native_utils and native_solver:
        rc_v, out_v, _ = run_cmd([native_env or "blockMesh", "-version"] if native_env else ["blockMesh", "-help"], timeout=30)
        rc_b, out_b, err_b = run_cmd(["blockMesh", "-help"], timeout=30)
        if rc_b == 0 or "Usage" in out_b or "Usage" in err_b:
            return [
                CheckResult("OpenFOAM", PASS, f"native OpenFOAM; blockMesh at {native_utils}"),
                CheckResult("CFD solver", PASS, f"{solver} at {native_solver}"),
            ]
        return [CheckResult("OpenFOAM", FAIL, f"native blockMesh failed to respond: {(err_b or out_b)[:200]}")]
    if native_utils and not native_solver:
        return [
            CheckResult(
                "OpenFOAM",
                FAIL,
                f"native OpenFOAM found (blockMesh at {native_utils}) but solver '{solver}' is missing",
                "Source the matching OpenFOAM bashrc or fix cfd.solver in configs/default.yaml.",
            )
        ]
    return probe_docker_openfoam(image, solver, timeout=timeout)


def check_torch_accelerator() -> CheckResult:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            import torch

        if torch.cuda.is_available():
            return CheckResult("Accelerator", PASS, f"CUDA {torch.version.cuda} ({torch.cuda.get_device_name(0)})")
        return CheckResult("Accelerator", WARN, "CPU only (CUDA not available); fine for the PoC, slower for training")
    except Exception as exc:  # noqa: BLE001
        return CheckResult("Accelerator", WARN, f"could not query torch: {exc}")


def artifact_dirs_writable(paths: dict[str, Path]) -> list[CheckResult]:
    results: list[CheckResult] = []
    for label, path in paths.items():
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink()
            results.append(CheckResult(f"dir:{label}", PASS, str(path)))
        except OSError as exc:
            results.append(CheckResult(f"dir:{label}", FAIL, f"{path}: {exc}"))
    return results


def git_commit(root: Path) -> str:
    rc, out, _ = run_cmd(["git", "rev-parse", "--short=12", "HEAD"], timeout=15, cwd=root)
    if rc != 0 or not out.strip():
        return "uncommitted"
    rc2, status, _ = run_cmd(["git", "status", "--porcelain"], timeout=15, cwd=root)
    dirty = "-dirty" if rc2 == 0 and status.strip() else ""
    return out.strip() + dirty


def platform_summary() -> dict[str, str]:
    return {
        "python": sys.version.replace("\n", " "),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
