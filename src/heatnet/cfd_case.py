"""OpenFOAM CHT case setup for one HeatNet design (Phase 3).

Writes the dictionaries and initial fields for the steady-state conjugate heat transfer
solver ``chtMultiRegionSimpleFoam`` on a mesh that has already been converted and split
into the ``fluid`` and ``solid`` regions (Phase 2, ``openfoam.run_mesh_pipeline``).

Physics
-------
* Fluid (air): RANS kOmegaSST, constant properties, ``rhoConst`` equation of state
  (density fixed at ``materials.fluid.rho``), no gravity.  Energy equation is the
  constant-property advection-diffusion equation rho*cp*(u.grad T) = div(k grad T)
  with turbulent diffusivity folded into ``nuEff``/``alphaEff``.  RAS (not laminar)
  because the fin-gap Reynolds number reaches ~2e4 at the top of the parameter
  range, where steady laminar SIMPLE limit-cycles on fin-tip separation (live
  pilot, corner case hn-0002); the solid region keeps the laminar dictionary
  (unused for conduction-only physics).
* Solid (aluminium): constant isotropic conductivity, ``heatedBase`` receives the design
  heat flux ``heat_flux_w_m2``; all other solid outer boundaries are adiabatic.
* Fluid boundaries: uniform velocity and temperature at ``inlet``, fixed static pressure
  at ``outlet``, no-slip adiabatic ``top`` wall, no-slip ``fluid_to_solid`` interface.
* Solid-fluid interfaces are conformal mapped walls coupled with
  ``compressible::turbulentTemperatureCoupledBaffleMixed``.

All units are SI inside OpenFOAM; the manifest parameters are converted to SI here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from heatnet.config import ProjectConfig

P_ATM = 101325.0
T_STD = 298.15

FLUID_PATCHES = ("frontAndBack", "inlet", "top", "outlet", "fluid_to_solid")
SOLID_PATCHES = ("frontAndBack", "heatedBase", "solidSides", "solid_to_fluid")

def _fmt(value: float) -> str:
    return f"{float(value):.10g}"


def foam_header(cls: str, obj: str, location: str | None = None) -> str:
    loc = f'    location    "{location}";\n' if location else ""
    return (
        "FoamFile\n{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {cls};\n"
        f"{loc}"
        f"    object      {obj};\n"
        "}\n"
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


REGION_PROPERTIES = foam_header("dictionary", "regionProperties", "constant") + """regions
(
    fluid   (fluid)
    solid   (solid)
);
"""


# --------------------------------------------------------------------------------------
# Thermophysical properties
# --------------------------------------------------------------------------------------
def fluid_thermophysical_properties(cfg: ProjectConfig) -> str:
    f = cfg.materials.fluid
    pr = f["mu"] * f["cp"] / f["k"]
    return foam_header("dictionary", "thermophysicalProperties", "constant") + f"""thermoType
{{
    type            heRhoThermo;
    mixture         pureMixture;
    transport       const;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight       28.966;
    }}
    thermodynamics
    {{
        Cp              {_fmt(f['cp'])};
        Hf              0;
    }}
    transport
    {{
        mu              {_fmt(f['mu'])};
        Pr              {_fmt(pr)};
    }}
    equationOfState
    {{
        rho             {_fmt(f['rho'])};
    }}
}}
"""


def solid_thermophysical_properties(cfg: ProjectConfig) -> str:
    s = cfg.materials.solid
    return foam_header("dictionary", "thermophysicalProperties", "constant") + f"""thermoType
{{
    type            heSolidThermo;
    mixture         pureMixture;
    transport       constIso;
    thermo          hConst;
    equationOfState rhoConst;
    specie          specie;
    energy          sensibleEnthalpy;
}}

mixture
{{
    specie
    {{
        molWeight       26.98;
    }}
    thermodynamics
    {{
        Hf              0;
        Sf              0;
        Cp              {_fmt(s['cp'])};
    }}
    transport
    {{
        kappa           {_fmt(s['k'])};
    }}
    equationOfState
    {{
        rho             {_fmt(s['rho'])};
    }}
}}
"""


TURBULENCE_PROPERTIES = foam_header("dictionary", "turbulenceProperties", "constant") + """simulationType  laminar;
"""

# Fluid-region turbulence model (see module docstring). The solid region keeps
# the laminar dictionary above; it is not used by the conduction-only solid.
FLUID_RAS_PROPERTIES = foam_header("dictionary", "turbulenceProperties", "constant") + """simulationType  RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""

GRAVITY = foam_header("dictionary", "g", "constant").replace(
    "class       dictionary;", "class       uniformDimensionedVectorField;"
) + """dimensions      [0 1 -2 0 0 0 0];
value           (0 0 0);
"""


# --------------------------------------------------------------------------------------
# Solver control
# --------------------------------------------------------------------------------------
def control_dict(cfg: ProjectConfig, end_time: int, write_interval: int | None) -> str:
    wi = end_time if write_interval is None else write_interval
    return foam_header("dictionary", "controlDict", "system") + f"""application     {cfg.cfd.solver};
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1;
writeControl    timeStep;
writeInterval   {wi};
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
"""


TOP_FV_SCHEMES = foam_header("dictionary", "fvSchemes", "system") + """ddtSchemes {}
gradSchemes {}
divSchemes {}
laplacianSchemes {}
interpolationSchemes {}
snGradSchemes {}
"""

TOP_FV_SOLUTION = foam_header("dictionary", "fvSolution", "system") + """SIMPLE
{
    energyCoupling
    {
        iterations      20;
        convergence
        {
            h               1e-5;
        }
    }
}
"""

FLUID_FV_SCHEMES = foam_header("dictionary", "fvSchemes", "system") + """ddtSchemes
{
    default         steadyState;
}
gradSchemes
{
    default         Gauss linear;
}
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss upwind;
    div(phi,h)      bounded Gauss upwind;
    div(phi,K)      bounded Gauss upwind;
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div(phid,p)     bounded Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes
{
    default         Gauss linear limited 0.5;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         limited 0.5;
}
wallDist
{
    method          meshWave;
}
"""

FLUID_FV_SOLUTION = foam_header("dictionary", "fvSolution", "system") + """solvers
{
    rho
    {
        solver          PCG;
        preconditioner  DIC;
        tolerance       1e-8;
        relTol          0;
    }
    p_rgh
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-8;
        relTol          0.01;
    }
    "(U|h|k|omega|epsilon)"
    {
        solver          PBiCGStab;
        preconditioner  DILU;
        tolerance       1e-8;
        relTol          0.01;
    }
}

SIMPLE
{
    momentumPredictor       yes;
    nNonOrthogonalCorrectors 2;
    residualControl
    {
        U               1e-5;
        h               1e-5;
        p_rgh           1e-5;
    }
}

relaxationFactors
{
    fields
    {
        rho             1.0;
        p_rgh           0.3;
    }
    equations
    {
        U               0.3;
        h               0.95;
        k               0.7;
        omega           0.7;
    }
}
"""

SOLID_FV_SCHEMES = foam_header("dictionary", "fvSchemes", "system") + """ddtSchemes
{
    default         steadyState;
}
gradSchemes
{
    default         Gauss linear;
}
divSchemes
{
    default         none;
}
laplacianSchemes
{
    default         Gauss linear limited 0.5;
}
interpolationSchemes
{
    default         linear;
}
snGradSchemes
{
    default         limited 0.5;
}
"""

SOLID_FV_SOLUTION = foam_header("dictionary", "fvSolution", "system") + """solvers
{
    h
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-8;
        relTol          0.01;
    }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    residualControl
    {
        h               1e-5;
    }
}

relaxationFactors
{
    fields
    {
    }
    equations
    {
        h               0.99;
    }
}
"""

CHANGE_DICTIONARY = foam_header("dictionary", "changeDictionaryDict", "system") + """boundary
{
    frontAndBack
    {
        type            empty;
    }
}
"""


# --------------------------------------------------------------------------------------
# Initial / boundary fields
# --------------------------------------------------------------------------------------
def fluid_T(inlet_temp_k: float) -> str:
    t = _fmt(inlet_temp_k)
    return foam_header("volScalarField", "T", "0") + f"""dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            fixedValue;
        value           uniform {t};
    }}
    outlet
    {{
        type            zeroGradient;
    }}
    top
    {{
        type            zeroGradient;
    }}
    fluid_to_solid
    {{
        type            compressible::turbulentTemperatureCoupledBaffleMixed;
        Tnbr            T;
        kappaMethod     fluidThermo;
        value           uniform {t};
    }}
}}
"""


def fluid_U(inlet_velocity_mps: float) -> str:
    u = _fmt(inlet_velocity_mps)
    return foam_header("volVectorField", "U", "0") + f"""dimensions      [0 1 -1 0 0 0 0];
internalField   uniform ({u} 0 0);
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            fixedValue;
        value           uniform ({u} 0 0);
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform (0 0 0);
        value           uniform ({u} 0 0);
    }}
    top
    {{
        type            fixedValue;
        value           uniform (0 0 0);
    }}
    fluid_to_solid
    {{
        type            fixedValue;
        value           uniform (0 0 0);
    }}
}}
"""


def fluid_p() -> str:
    p = _fmt(P_ATM)
    return foam_header("volScalarField", "p", "0") + f"""dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            zeroGradient;
    }}
    outlet
    {{
        type            fixedValue;
        value           uniform {p};
    }}
    top
    {{
        type            zeroGradient;
    }}
    fluid_to_solid
    {{
        type            zeroGradient;
    }}
}}
"""


def fluid_p_rgh() -> str:
    p = _fmt(P_ATM)
    return foam_header("volScalarField", "p_rgh", "0") + f"""dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            fixedFluxPressure;
        value           uniform {p};
    }}
    outlet
    {{
        type            fixedValue;
        value           uniform {p};
    }}
    top
    {{
        type            fixedFluxPressure;
        value           uniform {p};
    }}
    fluid_to_solid
    {{
        type            fixedFluxPressure;
        value           uniform {p};
    }}
}}
"""


# Inlet turbulence specification for the RAS fluid: 5% intensity with a
# mixing length at the fin-gap scale. k0/omega0 follow the standard
# turbulentIntensityKineticEnergyInlet / mixing-length relations.
TURBULENT_INTENSITY = 0.05
MIXING_LENGTH_M = 0.01


def _inlet_tke(velocity_mps: float) -> float:
    return 1.5 * (TURBULENT_INTENSITY * velocity_mps) ** 2


def _inlet_omega(velocity_mps: float) -> float:
    return _inlet_tke(velocity_mps) ** 0.5 / (0.09 ** 0.25 * MIXING_LENGTH_M)


def fluid_k(velocity_mps: float) -> str:
    k0 = _fmt(_inlet_tke(velocity_mps))
    return foam_header("volScalarField", "k", "0") + f"""dimensions      [0 2 -2 0 0 0 0];
internalField   uniform {k0};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            turbulentIntensityKineticEnergyInlet;
        intensity       {TURBULENT_INTENSITY};
        value           uniform {k0};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {k0};
        value           uniform {k0};
    }}
    top
    {{
        type            kqRWallFunction;
        value           uniform 0.0001;
    }}
    fluid_to_solid
    {{
        type            kqRWallFunction;
        value           uniform 0.0001;
    }}
}}
"""


def fluid_omega(velocity_mps: float) -> str:
    w0 = _fmt(_inlet_omega(velocity_mps))
    return foam_header("volScalarField", "omega", "0") + f"""dimensions      [0 0 -1 0 0 0 0];
internalField   uniform {w0};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    inlet
    {{
        type            turbulentMixingLengthFrequencyInlet;
        mixingLength    {MIXING_LENGTH_M};
        value           uniform {w0};
    }}
    outlet
    {{
        type            inletOutlet;
        inletValue      uniform {w0};
        value           uniform {w0};
    }}
    top
    {{
        type            omegaWallFunction;
        value           uniform {w0};
    }}
    fluid_to_solid
    {{
        type            omegaWallFunction;
        value           uniform {w0};
    }}
}}
"""


def fluid_nut() -> str:
    return foam_header("volScalarField", "nut", "0") + """dimensions      [0 2 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    frontAndBack
    {
        type            empty;
    }
    inlet
    {
        type            fixedValue;
        value           uniform 0;
    }
    outlet
    {
        type            calculated;
        value           uniform 0;
    }
    top
    {
        type            nutUSpaldingWallFunction;
        value           uniform 0;
    }
    fluid_to_solid
    {
        type            nutUSpaldingWallFunction;
        value           uniform 0;
    }
}
"""


def fluid_alphat() -> str:
    """Turbulent thermal diffusivity field required by compressible RAS.

    The energy equation reads ``alphat`` alongside ``nut``; omitting it makes
    the solver abort at startup ("cannot find file 0/fluid/alphat").
    In compressible ``chtMultiRegionSimpleFoam``, ``alphat`` is dynamic
    turbulent thermal diffusivity (``kg/(m*s)``, i.e. ``[1 -1 -1 0 0 0 0]``)
    and must use ``compressible::alphatJayatillekeWallFunction`` (the
    unqualified name resolves to the incompressible version, which aborts
    looking up ``transportProperties``).
    """
    return foam_header("volScalarField", "alphat", "0") + """dimensions      [1 -1 -1 0 0 0 0];
internalField   uniform 0;
boundaryField
{
    frontAndBack
    {
        type            empty;
    }
    inlet
    {
        type            fixedValue;
        value           uniform 0;
    }
    outlet
    {
        type            calculated;
        value           uniform 0;
    }
    top
    {
        type            compressible::alphatJayatillekeWallFunction;
        Prt             0.85;
        value           uniform 0;
    }
    fluid_to_solid
    {
        type            compressible::alphatJayatillekeWallFunction;
        Prt             0.85;
        value           uniform 0;
    }
}
"""


def solid_T(inlet_temp_k: float, heat_flux_w_m2: float) -> str:
    t = _fmt(inlet_temp_k)
    q = _fmt(heat_flux_w_m2)
    return foam_header("volScalarField", "T", "0") + f"""dimensions      [0 0 0 1 0 0 0];
internalField   uniform {t};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    heatedBase
    {{
        type            externalWallHeatFluxTemperature;
        mode            flux;
        q               uniform {q};
        kappaMethod     solidThermo;
        value           uniform {t};
    }}
    solidSides
    {{
        type            zeroGradient;
    }}
    solid_to_fluid
    {{
        type            compressible::turbulentTemperatureCoupledBaffleMixed;
        Tnbr            T;
        kappaMethod     solidThermo;
        value           uniform {t};
    }}
}}
"""


def solid_p() -> str:
    p = _fmt(P_ATM)
    return foam_header("volScalarField", "p", "0") + f"""dimensions      [1 -1 -2 0 0 0 0];
internalField   uniform {p};
boundaryField
{{
    frontAndBack
    {{
        type            empty;
    }}
    heatedBase
    {{
        type            zeroGradient;
    }}
    solidSides
    {{
        type            zeroGradient;
    }}
    solid_to_fluid
    {{
        type            zeroGradient;
    }}
}}
"""


# Fluid patches carrying RAS wall functions (k/nut/omega/alphat). gmshToFoam
# emits every patch as type "patch", but wall-function patch fields enforce
# wall patches (checkType via isA<wallFvPatch>) and abort otherwise.
# Only "top" needs flipping patch -> wall. The coupled patch must KEEP the
# "mappedWall" type splitMeshRegions assigns it: mappedWall multiply-inherits
# mappedPatchBase + wallFvPatch, so it satisfies BOTH the coupled BC's
# mapped-patch requirement (turbulentTemperatureCoupledBaffleMixed) and the
# wall functions' wall requirement. Flipping it to plain "wall" breaks the
# coupling ("Type should be a mappedPatch") — verified live on the pilot host.
FLUID_WALL_PATCHES = ("top",)
FLUID_MAPPED_PATCHES = ("fluid_to_solid",)


def ensure_fluid_wall_patch_types(case_dir: str | Path) -> list[str]:
    """Enforce mesh patch types the fluid BCs require in polyMesh/boundary.

    - ``FLUID_WALL_PATCHES`` (``top``): flipped to ``type wall;`` (gmshToFoam
      emits ``patch``; wall-function fields abort in checkType otherwise).
    - ``FLUID_MAPPED_PATCHES`` (``fluid_to_solid``): verified to still be a
      ``mapped*`` type and left untouched (see FLUID_WALL_PATCHES note).

    Idempotent. Returns the wall patches enforced. Raises if a required patch
    is missing or has an unexpected type, so mesh/patch drift fails loudly
    here instead of as a solver abort.

    The rewrite locates each patch block by brace matching and replaces only
    its ``type`` entry, so it is insensitive to the exact entry order/spacing
    gmshToFoam + splitMeshRegions emit (a header-regex version missed the
    coupled patch block in the live pilot, and a patch|wall-only version
    missed its ``mappedWall`` type).
    """
    boundary = Path(case_dir) / "constant" / "fluid" / "polyMesh" / "boundary"
    text = boundary.read_text(encoding="utf-8", errors="replace")
    original = text
    for name in FLUID_WALL_PATCHES:
        text = _set_patch_type_wall(text, name, boundary)
    for name in FLUID_MAPPED_PATCHES:
        text = _ensure_mapped_patch_type(text, name, boundary)
    if text != original:
        boundary.write_text(text, encoding="utf-8")
    return list(FLUID_WALL_PATCHES)


def _find_patch_block(text: str, name: str, boundary: Path) -> tuple[int, int]:
    """Return (start, end) span of patch ``name``'s block in boundary text."""
    m = re.search(rf"\b{re.escape(name)}\s*\{{", text)
    if m is None:
        raise RuntimeError(
            f"fluid patch {name!r} not found in {boundary}; "
            "mesh patch naming has drifted from the CHT dictionaries"
        )
    depth = 0
    for i in range(m.end() - 1, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return m.start(), i + 1
    raise RuntimeError(f"unbalanced braces in {boundary} after patch {name!r}")


def _patch_type_word(block: str) -> str | None:
    m = re.search(r"\btype\s+([\w:]+)", block)
    return m.group(1) if m else None


def _set_patch_type_wall(text: str, name: str, boundary: Path) -> str:
    """Replace the ``type`` entry of patch ``name`` with ``wall`` in boundary text."""
    lo, hi = _find_patch_block(text, name, boundary)
    block = text[lo:hi]
    # Accept any current type word: gmshToFoam writes "patch".
    new_block, n = re.subn(r"(\btype\s+)[\w:]+(\s*;)", r"\g<1>wall\g<2>", block, count=1)
    if n == 0:
        raise RuntimeError(f"fluid patch {name!r} in {boundary} has no type entry")
    return text[:lo] + new_block + text[hi:]


def _ensure_mapped_patch_type(text: str, name: str, boundary: Path) -> str:
    """Require patch ``name`` to keep a mapped* type (coupled interface).

    Self-healing: an earlier version of this helper flipped the coupled
    patch to plain ``wall`` (breaking the mapped coupling BC); if the block
    still carries the mappedWall entries (``sampleRegion``), restore
    ``mappedWall`` so already-prepared case directories recover on rerun.
    """
    lo, hi = _find_patch_block(text, name, boundary)
    block = text[lo:hi]
    ptype = _patch_type_word(block)
    if ptype is not None and ptype.startswith("mapped"):
        return text
    if ptype == "wall" and "sampleRegion" in block:
        new_block, n = re.subn(
            r"(\btype\s+)[\w:]+(\s*;)", r"\g<1>mappedWall\g<2>", block, count=1
        )
        assert n == 1  # guaranteed by _patch_type_word match above
        return text[:lo] + new_block + text[hi:]
    raise RuntimeError(
        f"coupled fluid patch {name!r} in {boundary} must keep a mapped* "
        f"type (splitMeshRegions emits mappedWall), found {ptype!r}"
    )



def write_case_setup(
    case_dir: str | Path,
    cfg: ProjectConfig,
    parameters: Mapping[str, Any],
    *,
    end_time: int | None = None,
    write_interval: int | None = None,
) -> None:
    """Write all OpenFOAM dictionaries and 0/ fields for one design configuration.

    Expects ``constant/fluid/polyMesh`` and ``constant/solid/polyMesh`` to exist already.
    Never touches the mesh data; safe to call again to refresh BCs/properties.
    """
    case_dir = Path(case_dir)
    end = int(end_time if end_time is not None else cfg.cfd.end_time)

    system = case_dir / "system"
    constant = case_dir / "constant"
    for region in ("fluid", "solid"):
        (system / region).mkdir(parents=True, exist_ok=True)
        (constant / region).mkdir(parents=True, exist_ok=True)
        (case_dir / "0" / region).mkdir(parents=True, exist_ok=True)

    (system / "controlDict").write_text(control_dict(cfg, end, write_interval), encoding="utf-8")
    (system / "fvSchemes").write_text(TOP_FV_SCHEMES, encoding="utf-8")
    (system / "fvSolution").write_text(TOP_FV_SOLUTION, encoding="utf-8")
    (constant / "regionProperties").write_text(REGION_PROPERTIES, encoding="utf-8")

    (system / "fluid" / "fvSchemes").write_text(FLUID_FV_SCHEMES, encoding="utf-8")
    (system / "fluid" / "fvSolution").write_text(FLUID_FV_SOLUTION, encoding="utf-8")
    (system / "fluid" / "changeDictionaryDict").write_text(CHANGE_DICTIONARY, encoding="utf-8")
    (system / "solid" / "fvSchemes").write_text(SOLID_FV_SCHEMES, encoding="utf-8")
    (system / "solid" / "fvSolution").write_text(SOLID_FV_SOLUTION, encoding="utf-8")
    (system / "solid" / "changeDictionaryDict").write_text(CHANGE_DICTIONARY, encoding="utf-8")

    (constant / "fluid" / "thermophysicalProperties").write_text(
        fluid_thermophysical_properties(cfg), encoding="utf-8"
    )
    (constant / "fluid" / "turbulenceProperties").write_text(FLUID_RAS_PROPERTIES, encoding="utf-8")
    (constant / "solid" / "thermophysicalProperties").write_text(
        solid_thermophysical_properties(cfg), encoding="utf-8"
    )
    (constant / "solid" / "turbulenceProperties").write_text(TURBULENCE_PROPERTIES, encoding="utf-8")
    (constant / "g").write_text(GRAVITY, encoding="utf-8")
    (constant / "regionProperties").write_text(REGION_PROPERTIES, encoding="utf-8")

    inlet_temp = float(parameters["inlet_temp_k"])
    velocity = float(parameters["inlet_velocity_mps"])
    heat_flux = float(parameters["heat_flux_w_m2"])

    fluid0 = case_dir / "0" / "fluid"
    (fluid0 / "T").write_text(fluid_T(inlet_temp), encoding="utf-8")
    (fluid0 / "U").write_text(fluid_U(velocity), encoding="utf-8")
    (fluid0 / "p").write_text(fluid_p(), encoding="utf-8")
    (fluid0 / "p_rgh").write_text(fluid_p_rgh(), encoding="utf-8")
    (fluid0 / "k").write_text(fluid_k(velocity), encoding="utf-8")
    (fluid0 / "omega").write_text(fluid_omega(velocity), encoding="utf-8")
    (fluid0 / "nut").write_text(fluid_nut(), encoding="utf-8")
    (fluid0 / "alphat").write_text(fluid_alphat(), encoding="utf-8")

    solid0 = case_dir / "0" / "solid"
    (solid0 / "T").write_text(solid_T(inlet_temp, heat_flux), encoding="utf-8")
    (solid0 / "p").write_text(solid_p(), encoding="utf-8")
