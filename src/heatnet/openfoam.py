"""OpenFOAM on Docker: mesh conversion, region splitting and checkMesh parsing.

Phase 2 needs only the mesh path:
    Gmsh MSH 2.2 -> gmshToFoam -> splitMeshRegions -cellZones -> checkMesh per region

The container mounts the case directory at ``/case`` and sources the OpenFOAM
environment automatically. Later phases reuse ``run_openfoam_script`` for CFD runs.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OPENFOAM_ENV = 'for f in /opt/openfoam*/etc/bashrc /usr/lib/openfoam/openfoam*/etc/bashrc; do [ -f "$f" ] && source "$f" && break; done\n'

# Minimal dictionaries required by gmshToFoam / splitMeshRegions / checkMesh.
# Phase 3 writes the full solver configuration (thermophysical properties, BCs, schemes).
CONTROL_DICT = """FoamFile
{
    format      ascii;
    class       dictionary;
    object      controlDict;
}
application     chtMultiRegionSimpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         1000;
deltaT          1;
writeControl    timeStep;
writeInterval   1000;
purgeWrite      1;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
"""

FV_SCHEMES = """FoamFile
{
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes { default none; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
"""

FV_SOLUTION = """FoamFile
{
    format      ascii;
    class       dictionary;
    object      fvSolution;
}
solvers
{
}
"""

REGION_PROPERTIES = """FoamFile
{
    format      ascii;
    class       dictionary;
    object      regionProperties;
}
regions
(
    fluid   (fluid)
    solid   (solid)
);
"""

REGIONS: tuple[str, ...] = ("fluid", "solid")

CHANGE_DICTIONARY_SCRIPT = r"""
set +e
for r in fluid solid; do
  changeDictionary -region "$r" > "log.changeDictionary.$r" 2>&1
  echo $? > "log.changeDictionary.$r.rc"
done
exit 0
"""

# Note: `timeout` runs inside the container so a hung solver is killed cleanly
# (exit code 124) even though the docker client is still waiting.
def solver_script(solver: str, timeout_s: int) -> str:
    return (
        "set +e\n"
        f"timeout {int(timeout_s)} {solver} > log.{solver} 2>&1\n"
        f"echo $? > log.{solver}.rc\n"
        "exit 0\n"
    )

MESH_PIPELINE_SCRIPT = r"""
set +e
gmshToFoam mesh/heatnet.msh > log.gmshToFoam 2>&1
echo $? > log.gmshToFoam.rc
if [ "$(cat log.gmshToFoam.rc)" != "0" ]; then exit 10; fi
splitMeshRegions -cellZones -overwrite > log.splitMeshRegions 2>&1
echo $? > log.splitMeshRegions.rc
if [ "$(cat log.splitMeshRegions.rc)" != "0" ]; then exit 20; fi
# Gmsh works in millimetres; OpenFOAM solver physics is in SI metres. Scale each
# region's polyMesh once, before checkMesh and before any solver sees the mesh.
for r in fluid solid; do
  transformPoints -region "$r" -scale '(0.001 0.001 0.001)' > "log.transformPoints.$r" 2>&1
  echo $? > "log.transformPoints.$r.rc"
  if [ "$(cat log.transformPoints.$r.rc)" != "0" ]; then exit 30; fi
  checkMesh -region "$r" > "log.checkMesh.$r" 2>&1
  echo $? > "log.checkMesh.$r.rc"
done
exit 0
"""


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CommandCheck:
    name: str
    ok: bool
    returncode: int | None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class RegionCheck:
    name: str
    ok: bool
    cells: int = 0
    max_non_orthogonality: float | None = None
    max_skewness: float | None = None
    max_aspect_ratio: float | None = None
    failed_checks: int = 0
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class MeshPipelineResult:
    ok: bool
    commands: dict[str, CommandCheck] = field(default_factory=dict)
    regions: dict[str, RegionCheck] = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "error": self.error,
            "commands": {k: asdict(v) for k, v in self.commands.items()},
            "regions": {k: asdict(v) for k, v in self.regions.items()},
        }



def host_user_args() -> list[str]:
    """``docker run`` user mapping so container outputs are host-owned.

    Without this the container runs as root and every file it creates in the
    mounted case directory is root-owned; later host-side steps (Phase-3
    solver dictionaries, dataset build) then fail with PermissionError.
    HOME is redirected because an arbitrary uid has no passwd home for the
    OpenFOAM environment to initialise. Windows hosts have no getuid and
    Docker Desktop file sharing handles ownership there, so this is a no-op.
    """
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return ["--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"]
    return []


def run_openfoam_script(image: str, case_dir: str | Path, script: str, timeout_s: int = 300) -> CommandResult:
    """Run a bash snippet inside the OpenFOAM container with ``case_dir`` mounted at /case."""
    docker = shutil.which("docker")
    case_dir = Path(case_dir).resolve()
    t0 = time.perf_counter()
    if docker is None:
        return CommandResult(127, "", "docker CLI not found on PATH", 0.0)
    mount = f"{case_dir.as_posix()}:/case"
    args = [
        docker,
        "run",
        "--rm",
        *host_user_args(),
        "-v",
        mount,
        "-w",
        "/case",
        "--entrypoint",
        "bash",
        image,
        "-c",
        OPENFOAM_ENV + script,
    ]
    try:
        proc = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            encoding="utf-8",
            errors="replace",
        )
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "", round(time.perf_counter() - t0, 3))
    except subprocess.TimeoutExpired:
        return CommandResult(124, "", f"timed out after {timeout_s}s", round(time.perf_counter() - t0, 3))
    except OSError as exc:  # pragma: no cover - platform specific
        return CommandResult(1, "", str(exc), round(time.perf_counter() - t0, 3))


def write_mesh_case_files(case_dir: str | Path) -> None:
    """Write the minimal OpenFOAM dictionaries needed to convert and check a mesh."""
    case_dir = Path(case_dir)
    system = case_dir / "system"
    constant = case_dir / "constant"
    system.mkdir(parents=True, exist_ok=True)
    constant.mkdir(parents=True, exist_ok=True)
    (system / "controlDict").write_text(CONTROL_DICT, encoding="utf-8")
    (system / "fvSchemes").write_text(FV_SCHEMES, encoding="utf-8")
    (system / "fvSolution").write_text(FV_SOLUTION, encoding="utf-8")
    (constant / "regionProperties").write_text(REGION_PROPERTIES, encoding="utf-8")


def clean_mesh_artifacts(case_dir: str | Path) -> None:
    """Remove previously generated OpenFOAM mesh data and logs from a case directory."""
    case_dir = Path(case_dir)
    constant = case_dir / "constant"
    for rel in ("polyMesh", "fluid", "solid", "cellToRegion"):
        target = constant / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.exists():
            target.unlink()
    for log in case_dir.glob("log.*"):
        if log.is_file():
            log.unlink()


def _read_log(case_dir: Path, name: str) -> tuple[int | None, str]:
    log_path = case_dir / f"log.{name}"
    rc_path = case_dir / f"log.{name}.rc"
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    rc: int | None = None
    if rc_path.exists():
        try:
            rc = int(rc_path.read_text(encoding="utf-8").strip())
        except ValueError:
            rc = None
    return rc, text


def _first_fatal(text: str) -> list[str]:
    errors: list[str] = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "FOAM FATAL" in line:
            snippet = " ".join(part.strip() for part in lines[i : i + 3] if part.strip())
            errors.append(snippet[:300])
            break
    return errors


def parse_check_mesh(text: str, name: str, returncode: int | None = None) -> RegionCheck:
    """Parse a ``checkMesh`` log into a RegionCheck."""
    errors: list[str] = []
    failed_match = re.search(r"Failed\s+(\d+)\s+mesh checks", text)
    failed_checks = int(failed_match.group(1)) if failed_match else 0
    if failed_match:
        errors.append(failed_match.group(0))

    fatal = _first_fatal(text)
    errors.extend(fatal)

    cells_match = re.search(r"^\s*cells:\s+(\d+)", text, flags=re.MULTILINE)
    cells = int(cells_match.group(1)) if cells_match else 0

    def _num(pattern: str) -> float | None:
        match = re.search(pattern, text)
        return float(match.group(1)) if match else None

    non_orth = _num(r"Mesh non-orthogonality Max:\s*([0-9.eE+-]+)")
    skewness = _num(r"Max skewness\s*=\s*([0-9.eE+-]+)")
    aspect = _num(r"Max aspect ratio\s*=\s*([0-9.eE+-]+)")

    if not text:
        errors.append(f"checkMesh log missing for region '{name}'")
    elif "Mesh OK." not in text and not errors:
        errors.append("checkMesh did not report 'Mesh OK.'")
    if returncode not in (None, 0):
        errors.append(f"checkMesh exited with code {returncode}")

    ok = (
        returncode in (None, 0)
        and "Mesh OK." in text
        and "FOAM FATAL" not in text
        and failed_checks == 0
    )
    return RegionCheck(
        name=name,
        ok=ok,
        cells=cells,
        max_non_orthogonality=non_orth,
        max_skewness=skewness,
        max_aspect_ratio=aspect,
        failed_checks=failed_checks,
        errors=tuple(errors),
    )


def run_mesh_pipeline(case_dir: str | Path, image: str, timeout_s: int = 300) -> MeshPipelineResult:
    """Convert ``mesh/heatnet.msh`` with gmshToFoam, split regions and checkMesh both regions."""
    case_dir = Path(case_dir)
    result = run_openfoam_script(image, case_dir, MESH_PIPELINE_SCRIPT, timeout_s=timeout_s)
    commands: dict[str, CommandCheck] = {}

    command_names = ("gmshToFoam", "splitMeshRegions", "transformPoints.fluid", "transformPoints.solid")
    for name in command_names:
        rc, text = _read_log(case_dir, name)
        ok = rc == 0 and "FOAM FATAL" not in text
        if rc is None:
            ok = False
        commands[name] = CommandCheck(
            name=name, ok=ok, returncode=rc, errors=tuple(_first_fatal(text)) if not ok else ()
        )

    regions: dict[str, RegionCheck] = {}
    for region in REGIONS:
        rc, text = _read_log(case_dir, f"checkMesh.{region}")
        regions[region] = parse_check_mesh(text, region, returncode=rc)

    error = ""
    if result.returncode != 0:
        error = (result.stderr or result.stdout).strip()[-300:]
        if not error:
            error = f"mesh pipeline exited with code {result.returncode}"
    elif not commands["gmshToFoam"].ok:
        error = "gmshToFoam failed"
    elif not commands["splitMeshRegions"].ok:
        error = "splitMeshRegions failed"
    elif not all(commands[f"transformPoints.{r}"].ok for r in REGIONS):
        error = "mesh unit scaling (transformPoints) failed"
    elif not all(r.ok for r in regions.values()):
        error = "checkMesh reported errors in " + ", ".join(r.name for r in regions.values() if not r.ok)

    ok = result.returncode == 0 and all(c.ok for c in commands.values()) and all(r.ok for r in regions.values())
    return MeshPipelineResult(ok=ok, commands=commands, regions=regions, error=error)


def run_change_dictionary(case_dir: str | Path, image: str, timeout_s: int = 120) -> dict[str, CommandCheck]:
    """Set patch types (frontAndBack -> empty) with ``changeDictionary`` in both regions."""
    case_dir = Path(case_dir)
    result = run_openfoam_script(image, case_dir, CHANGE_DICTIONARY_SCRIPT, timeout_s=timeout_s)
    checks: dict[str, CommandCheck] = {}
    for region in REGIONS:
        rc, text = _read_log(case_dir, f"changeDictionary.{region}")
        ok = rc == 0 and "FOAM FATAL" not in text
        checks[region] = CommandCheck(
            name=f"changeDictionary.{region}",
            ok=ok,
            returncode=rc,
            errors=tuple(_first_fatal(text)) if not ok else (),
        )
    if result.returncode != 0 and all(check.returncode is None for check in checks.values()):
        detail = (result.stderr or result.stdout).strip().replace("\n", " ")[-240:]
        raise RuntimeError(
            f"docker failed during changeDictionary (rc={result.returncode})"
            + (f": {detail}" if detail else "")
        )
    return checks


def run_solver(
    case_dir: str | Path,
    image: str,
    solver: str,
    timeout_s: int,
    wall_timeout_s: int | None = None,
) -> CommandResult:
    """Run the CHT solver inside the container with an in-container timeout (seconds)."""
    case_dir = Path(case_dir)
    wall = wall_timeout_s if wall_timeout_s is not None else timeout_s + 120
    result = run_openfoam_script(image, case_dir, solver_script(solver, timeout_s), timeout_s=wall)
    rc, _ = _read_log(case_dir, solver)
    if rc is not None:
        # Report the in-container exit code (124 = timeout) rather than the docker client code.
        return CommandResult(rc, result.stdout, result.stderr, result.elapsed_s)
    return result


def run_postprocess_snippet(
    case_dir: str | Path, image: str, name: str, script: str, timeout_s: int = 300
) -> CommandResult:
    """Run an arbitrary bash snippet in the OpenFOAM container (logs via ``name``)."""
    case_dir = Path(case_dir)
    body = (
        "set +e\n"
        f"{script}\n"
        "rc=$?\n"
        f"echo $rc > log.{name}.rc\n"
        "exit 0\n"
    )
    return run_openfoam_script(image, case_dir, body, timeout_s=timeout_s)


def run_vtk_export(case_dir: str | Path, image: str, timeout_s: int = 300) -> CommandResult:
    """Export the latest time of both regions to legacy ASCII VTK under ``VTK/``."""
    script = (
        "rm -rf VTK\n"
        "foamToVTK -region fluid -ascii -latestTime -fields '(T U p)' -overwrite > log.foamToVTK.fluid 2>&1\n"
        "rc1=$?\n"
        "foamToVTK -region solid -ascii -latestTime -fields '(T p)' -overwrite > log.foamToVTK.solid 2>&1\n"
        "rc2=$?\n"
        "[ $rc1 -eq 0 ] && [ $rc2 -eq 0 ]\n"
    )
    return run_postprocess_snippet(case_dir, image, "foamToVTK", script, timeout_s=timeout_s)


_POINT_RE = re.compile(r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)")


def polymesh_max_extent(case_dir: str | Path, region: str) -> float:
    """Return the largest absolute coordinate of a region polyMesh ``points`` file."""
    path = Path(case_dir) / "constant" / region / "polyMesh" / "points"
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    body = ""
    for i, line in enumerate(lines):
        if line.strip().isdigit():
            body = "\n".join(lines[i + 1 :])
            break
    if not body:
        raise ValueError(f"could not parse polyMesh points file: {path}")
    coords = _POINT_RE.findall(body)
    if not coords:
        raise ValueError(f"no points found in polyMesh points file: {path}")
    return max(max(abs(float(x)), abs(float(y)), abs(float(z))) for x, y, z in coords)


def scale_meshes_script(regions: list[str]) -> str:
    """Build a container script that scales the given region polyMeshes from mm to m."""
    lines = ["set +e", "cd /case"]
    for region in regions:
        lines += [
            f'transformPoints -region "{region}" -scale \'(0.001 0.001 0.001)\' > "log.transformPoints.{region}" 2>&1',
            f'echo $? > "log.transformPoints.{region}.rc"',
        ]
    lines.append("exit 0")
    return "\n".join(lines) + "\n"
