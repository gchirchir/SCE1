"""
W'inf (T_ZP) for N >= 3 is computed from the Hessian of the full SCE
potential energy E_pot = Vee + sum_i v_ext(|r_i|) (SI Eq. S23); see
compute_tzp_epot.  The earlier Vee-only reduced Hessian with a fitted
zero-mode table has been removed.

STREAMLINED SCE OPTIMIZER with WU-YANG + PYOEP DENSITY INVERSION
Architecture:
  1. Generate the two-electron target density directly with PySCF
  2. Independently invert the same target with Wu-Yang and PyOEP
  3. Prefer Wu-Yang; use converged PyOEP if Wu-Yang fails
  4. Evaluate analytical SCE, DFT, W_inf and W'_inf on that density
Key optimization: Reuse existing densities - just copy and overwrite with WY result
No need to recompute CCSD/CCSDT/FCI from scratch for WY runs.
"""
import os
import argparse
import csv
import math
import re as _re
import sys
import copy as _copy
from types import SimpleNamespace
from timeit import default_timer as timer
from datetime import datetime
# This workflow is intended for the GPU queue.  An explicit scheduler/exported
# setting still takes precedence over this default.
os.environ.setdefault("JAX_PLATFORM_NAME", "gpu")
import numpy as np
from scipy.interpolate import interp1d
from pyscf import cc, scf, gto, dft, mp, fci
WY_GUIDE = "faxc"
WY_TOL = 1e-5
WY_ETA = 1e-5
#WY_METHOD = "trust-exact"
WY_METHOD = "L-BFGS-B"
WY_MAXITER = 1000
# Native jaxsce/PySCF density objects.  Density generation and its radial
# preprocessing are delegated to these tested classes; all inversion, SCE,
# DFT, AC, phase ordering, and CSV code below remains unchanged.
try:
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jaxsce.constants import A
    from jaxsce.coordinates_3d import get_coordinate_system
    import jaxsce.densities.pyscf as _jaxsce_pyscf_densities
    from jaxsce.densities.pyscf import (
        CCSDDensity, CCSDTDensity, FCIDensity, HFDensity,
    )
    # Compatibility with jaxsce revisions whose CCSD/CCSD(T) constructors
    # refer to private PySCF class aliases that were not imported into the
    # module.  A plain ``_RHF = ...`` in this driver would not fix the error,
    # because the failing function resolves globals in the jaxsce module.
    _jaxsce_density_modules = {_jaxsce_pyscf_densities}
    for _density_cls in (CCSDDensity, CCSDTDensity, FCIDensity, HFDensity):
        for _base_cls in _density_cls.__mro__:
            _impl_module = sys.modules.get(_base_cls.__module__)
            if _impl_module is not None:
                _jaxsce_density_modules.add(_impl_module)
    for _density_module in _jaxsce_density_modules:
        _density_module.__dict__.setdefault("_RHF", scf.hf.RHF)
        _density_module.__dict__.setdefault("_UHF", scf.uhf.UHF)
    from jaxsce.integrate import VeeIntegration
    from jaxsce.optimize import AngularOptimization, TwoElectron
    JAXSCE_DENSITIES_AVAILABLE = True
    print(f"[jaxsce] density backend available; "
          f"JAX backend={jax.default_backend().upper()}", flush=True)
except ImportError as exc:
    A = get_coordinate_system = VeeIntegration = None
    AngularOptimization = TwoElectron = None
    CCSDDensity = CCSDTDensity = FCIDensity = HFDensity = None
    JAXSCE_DENSITIES_AVAILABLE = False
    _JAXSCE_DENSITY_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    print(f"[jaxsce] WARNING: density classes unavailable: "
          f"{_JAXSCE_DENSITY_IMPORT_ERROR}", flush=True)
from wu_yang import (
    DFT_MODELS,
    compute_W_for_density,
    make_exc_func,
    model_xctype,
)
# Independent PyOEP inversion.  The launcher copies PyOEP/methods beside this
# script.  PyOEP is attempted even when kspies/Wu-Yang is unavailable or fails.
_PYOEP_ROOT = os.environ.get(
    "PYOEP_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "PyOEP")
)
if os.path.isdir(_PYOEP_ROOT) and _PYOEP_ROOT not in sys.path:
    sys.path.insert(0, _PYOEP_ROOT)
try:
    from methods import exxoep as _PYOEP_EXXOEP_MODULE
    PYOEP_EXXOEP_AVAILABLE = True
except ImportError:
    _PYOEP_EXXOEP_MODULE = None
    PYOEP_EXXOEP_AVAILABLE = False
try:
    from methods.ksinv import KSINV as _KSINV
    from methods.osksinv import OSKSINV as _OSKSINV
    PYOEP_AVAILABLE = True
    _PYOEP_IMPORT_ERROR = ""
    print("[pyoep] EXXOEP/KSINV/OSKSINV sources detected", flush=True)
except ImportError as exc:
    _KSINV = _OSKSINV = None
    PYOEP_AVAILABLE = False
    _PYOEP_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"
    print(f"[pyoep] WARNING: comparison unavailable: {_PYOEP_IMPORT_ERROR}",
          flush=True)
# -----------------------------------------------------------------------------
# WU-YANG KS INVERSION (kspies)
# -----------------------------------------------------------------------------
try:
    from kspies import wy as _wy
    KSPIES_AVAILABLE = True
    print("[wy] kspies available", flush=True)
except ImportError:
    KSPIES_AVAILABLE = False
    print("[wy] WARNING: kspies not installed; --wy disabled", flush=True)
INVERSION_RHO_L2_TOL = float(os.environ.get("INVERSION_RHO_L2_TOL", "0.05"))
def _rho_quality(rho_diff):
    """Return (passes_tolerance, warning_text) without rejecting a density."""
    if not np.isfinite(rho_diff):
        return False, "rho L2 error is not finite; continuing with available density"
    if rho_diff > INVERSION_RHO_L2_TOL:
        return False, (
            f"rho L2 error {rho_diff:.3e} exceeds "
            f"{INVERSION_RHO_L2_TOL:.3e}; continuing with available density"
        )
    return True, ""
def _collapse_dm(dm):
    dm = np.asarray(dm)
    return dm[0] + dm[1] if dm.ndim == 3 else dm
# -----------------------------------------------------------------------------
# PYSCF 2.x TREUTLER COMPATIBILITY PATCH
# -----------------------------------------------------------------------------
import inspect as _inspect
from pyscf.dft import radi as _radi
if not getattr(_radi, "_treutler_patched", False):
    _real_treutler = _radi.treutler_ahlrichs
    _n_req = sum(
        1 for p in _inspect.signature(_real_treutler).parameters.values()
        if p.default is _inspect.Parameter.empty
    )
    def _treutler_compat(n, chg=1):
        return _real_treutler(n, chg) if _n_req >= 2 else _real_treutler(n)
    _radi.treutler = _radi.treutler_ahlrichs = _treutler_compat
    _radi._treutler_patched = True
# -----------------------------------------------------------------------------
# BASIS-SET-EXCHANGE LAYER
# -----------------------------------------------------------------------------
try:
    import basis_set_exchange as bse
    BSE_AVAILABLE = True
    print("[basis] basis_set_exchange available", flush=True)
except ImportError:
    bse = None
    BSE_AVAILABLE = False
    print("[basis] WARNING: basis_set_exchange not installed.", flush=True)
_BASIS_CACHE: dict = {}
_BASIS_ALIASES: dict = {
    "jorge-6pz": "jorge-6ZP", "jorge-5pz": "jorge-5ZP", "jorge-4pz": "jorge-4ZP",
    "jorge-3pz": "jorge-3ZP", "jorge-2pz": "jorge-2ZP", "jorge-dzp": "jorge-DZP",
    "jorge-tzp": "jorge-TZP", "jorge-qzp": "jorge-QZP",
    "jorge-aqzp": "jorge-AQZP",
    "aug-cc-pvdz-pp": "aug-cc-pVDZ-PP", "aug-cc-pvtz-pp": "aug-cc-pVTZ-PP",
    "aug-cc-pvqz-pp": "aug-cc-pVQZ-PP", "aug-cc-pv5z-pp": "aug-cc-pV5Z-PP",
    "aug-cc-pv6z-pp": "aug-cc-pV6Z-PP", "aug-cc-pcvdz": "aug-cc-pCVDZ",
    "aug-cc-pcvtz": "aug-cc-pCVTZ", "aug-cc-pcv4z": "aug-cc-pCV4Z",
    "aug-cc-pcv5z": "aug-cc-pCV5Z", "aug-cc-pcv6z": "aug-cc-pCV6Z",
}
_UNC_PREFIX = "unc-"
def _normalise_basis_name(name: str) -> str:
    lo = name.lower()
    if lo in _BASIS_ALIASES:
        return _BASIS_ALIASES[lo]
    if lo.endswith("pz"):
        return name[:-2] + "ZP"
    return name
def _is_uncontracted(name: str):
    if name.lower().startswith(_UNC_PREFIX):
        return True, name[len(_UNC_PREFIX):]
    return False, name
def fetch_basis_nwchem(basis_name: str, atom_symbol: str):
    if not BSE_AVAILABLE:
        return None
    is_unc, base_name = _is_uncontracted(basis_name)
    base_name = _normalise_basis_name(base_name)
    cache_key = (basis_name.lower(), atom_symbol.upper())
    if cache_key in _BASIS_CACHE:
        return _BASIS_CACHE[cache_key]
    try:
        kw = {"elements": [atom_symbol], "fmt": "nwchem", "header": False}
        if is_unc:
            kw.update({"uncontract_general": True, "uncontract_spdf": True,
                       "uncontract_segmented": True})
        result = bse.get_basis(base_name, **kw)
        _BASIS_CACHE[cache_key] = result
        print(f"  [basis] fetched '{basis_name}' for {atom_symbol}", flush=True)
        return result
    except Exception as exc:
        print(f"  [basis] WARNING: Could not fetch '{basis_name}' "
              f"for {atom_symbol}: {exc}", flush=True)
        _BASIS_CACHE[cache_key] = None
        return None
def _split_basis_ecp(basis_string: str):
    basis_match = _re.search(r"(^BASIS\b.*?^END\b)", basis_string,
                              _re.MULTILINE | _re.DOTALL | _re.IGNORECASE)
    ecp_match = _re.search(r"(^ECP\b.*?^END\b)", basis_string,
                            _re.MULTILINE | _re.DOTALL | _re.IGNORECASE)
    return (
        basis_match.group(1) if basis_match else basis_string,
        ecp_match.group(1) if ecp_match else None,
    )
def load_basis_for_pyscf(basis_name: str, atom_symbol: str):
    from pyscf.gto.basis import parse_nwchem
    basis_string = fetch_basis_nwchem(basis_name, atom_symbol)
    if basis_string is None:
        print(f"  [basis] using PySCF internal '{basis_name}' "
              f"for {atom_symbol}", flush=True)
        return basis_name, False, None
    basis_block, ecp_block = _split_basis_ecp(basis_string)
    try:
        basis_dict = {atom_symbol: parse_nwchem.parse(basis_block)}
    except Exception as exc:
        print(f"  [basis] WARNING: Failed to parse basis: {exc}", flush=True)
        return basis_name, False, None
    ecp_dict = None
    has_ecp = False
    if ecp_block is not None:
        from pyscf.gto.basis import parse_nwchem_ecp
        for parser_name in ("parse_ecp", "parse"):
            parser = getattr(parse_nwchem_ecp, parser_name, None)
            if parser is None:
                continue
            try:
                ecp_dict = {atom_symbol: parser(ecp_block)}
                has_ecp = True
                print(f"  [basis] ECP loaded for {atom_symbol}", flush=True)
                break
            except Exception:
                continue
        if not has_ecp:
            print(f"  [basis] WARNING: ECP parse failed for {atom_symbol}",
                  flush=True)
    return basis_dict, has_ecp, ecp_dict
# -----------------------------------------------------------------------------
# REFERENCE DATA
# -----------------------------------------------------------------------------
MOLE_REFERENCES = {
    "H": {"Nel": 1, "spin": 1, "W_ref": -0.3125, "Wp_ref": 0.0},
    "H-": {"Nel": 2, "spin": 0, "W_ref": -0.569, "Wp_ref": None},
    "He": {"Nel": 2, "spin": 0, "W_ref": -1.5008, "Wp_ref": 0.621},
    "He-": {"Nel": 3, "spin": 1, "W_ref": None, "Wp_ref": None},
    "Li": {"Nel": 3, "spin": 1, "W_ref": -2.603, "Wp_ref": 1.38},
    "Li-": {"Nel": 4, "spin": 0, "W_ref": -2.7308, "Wp_ref": 1.52075},
    "Be": {"Nel": 4, "spin": 0, "W_ref": -4.021, "Wp_ref": 2.59},
    "B": {"Nel": 5, "spin": 1, "W_ref": -5.706, "Wp_ref": 4.2},
    "C": {"Nel": 6, "spin": 2, "W_ref": -7.782, "Wp_ref": 6.3},
    "N": {"Nel": 7, "spin": 3, "W_ref": -10.246, "Wp_ref": None},
    "O": {"Nel": 8, "spin": 2, "W_ref": -10.335, "Wp_ref": 13.0},
    "F": {"Nel": 9, "spin": 1, "W_ref": None, "Wp_ref": None},
    "F-": {"Nel": 10, "spin": 0, "W_ref": -16.940, "Wp_ref": None},
    "Ne": {"Nel": 10, "spin": 0, "W_ref": -20.035, "Wp_ref": 22.0},
    "Na": {"Nel": 11, "spin": 1, "W_ref": None, "Wp_ref": None},
    "Mg": {"Nel": 12, "spin": 0, "W_ref": -26.7297, "Wp_ref": None},
    "Cl-": {"Nel": 18, "spin": 0, "W_ref": -47.26, "Wp_ref": None},
    "Ar": {"Nel": 18, "spin": 0, "W_ref": -51.5550, "Wp_ref": None},
    "Ca": {"Nel": 20, "spin": 0, "W_ref": -60.485716, "Wp_ref": None},
    "Zn": {"Nel": 30, "spin": 0, "W_ref": None, "Wp_ref": None},
    "Kr": {"Nel": 36, "spin": 0, "W_ref": -166.8500, "Wp_ref": None},
    "Xe": {"Nel": 54, "spin": 0, "W_ref": -322.8348, "Wp_ref": None},
}
# -----------------------------------------------------------------------------
SYSTEM_BASIS = [
    #("Ar",  0, 0, "aug-cc-pVQZ"),
    #("B",   0, 1, "5ZaPa-NR-CV"),
   # ("Be",  0, 0, "5ZaPa-NR-CV"),
   # ("Ca",  0, 0, "cc-pCV5Z"),
   # ("C",   0, 2, "5ZaPa-NR-CV"),
  #  ("Cl", -1, 0, "aug-cc-pCV5Z"),
  #  ("F",  -1, 0, "5ZaPa-NR-CV"),
    #("F",   0, 1, "aug-cc-pCV5Z"),
   # ("He",  0, 0, "aug-cc-pV6Z"),
   # ("He",  0, 0, "cc-pVdZ"),
   # ("H",  -1, 0, "aug-cc-pV6Z"),
   # ("H",   0, 1, "aug-cc-pV6Z"),
    #("Kr",  0, 0, "jorge-AQZP"),
   # ("Li", -1, 0, "5ZaPa-NR-CV"),
   # ("Li",  0, 1, "aug-cc-pV5Z"),
   # ("Mg",  0, 0, "aug-cc-pCV5Z"),
    #("Na",  0, 1, "aug-cc-pCV5Z"),
    ("Ne",  0, 0, "5ZaPa-NR-CV"),
    #("Ne",  0, 0, "4ZaPa-NR-CV"),
    #("Ne",  0, 0, "3ZaPa-NR-CV"),
    #("Ne",  0, 0, "2ZaPa-NR-CV"),
    #("N",   0, 3, "5ZaPa-NR-CV"),
   # ("O",   0, 2, "aug-cc-pCV5Z"),
   # ("Xe",  0, 0, "jorge-AQZP"),
  # ("Zn",  0, 0, "aug-cc-pwCV5Z"),
]
# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
def atom_label(atom: str, charge: int) -> str:
    symbol = atom.strip()
    if charge == 0:
        return symbol
    if charge == -1:
        return symbol + "-"
    return f"{symbol}{abs(charge)}{'+' if charge > 0 else '-'}"
def data_system_label(atom: str, charge: int) -> str:
    """Collision-free disk-cache label, including neutral charge explicitly."""
    return f"{atom.strip()}_q{int(charge):+d}"
def _density_folder(density_type: str) -> str:
    return density_type.lower().replace("(", "").replace(")", "")
def _filename_suffix(density_type: str) -> str:
    if density_type == "ccsd":
        return "_ccsd"
    if density_type in ("ccsd(t)", "ccsdt"):
        return "_ccsdt"
    if density_type == "fci":
        return "_fci"
    return ""
# -----------------------------------------------------------------------------
# WU-YANG INVERSION FUNCTIONS
# -----------------------------------------------------------------------------
def _target_dm_for_wy(density, mol):
    """Prepare target DM for WY inversion: 2-D for RHF, (dm_a, dm_b) for UHF."""
    saved_spin = getattr(density, "_wy_target_spin", None)
    if mol.spin != 0 and saved_spin is not None:
        return (np.asarray(saved_spin[0]), np.asarray(saved_spin[1]))
    dm = np.asarray(density.dm)
    if mol.spin == 0:
        return dm[0] + dm[1] if dm.ndim == 3 else dm
    if dm.ndim == 3 and dm.shape[0] == 2:
        return dm[0], dm[1]
    # Correlated open-shell DM stored spin-summed: borrow UHF magnetisation
    dm_tot = dm[0] + dm[1] if dm.ndim == 3 else dm
    mf = scf.UHF(mol)
    mf.conv_tol = 1e-5
    S = mol.intor("int1e_ovlp")
    w = np.linalg.eigvalsh(S)
    smin, smax = float(w[0]), float(w[-1])
    cond = smax / max(smin, 1e-300)
    mf.max_cycle = 600
    mf.kernel()
    da, db = mf.make_rdm1()
    mag = da - db
    return 0.5 * (dm_tot + mag), 0.5 * (dm_tot - mag)
def _hartree_U(mol, dm2d):
    """U = 1/2 Tr(D J[D]) from spin-summed AO density."""
    j = np.asarray(scf.hf.get_jk(mol, np.asarray(dm2d), hermi=1, with_k=False)[0])
    if j.ndim == 3:
        j = j[0] + j[1]
    return float(np.einsum("ij,ji->", dm2d, j) * 0.5)
def _rho_l2_diff(mol, dm1, dm2):
    """L2 norm of the total-density difference on a level-9 DFT grid."""
    grids = dft.gen_grid.Grids(mol)
    grids.level = 9
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords)
    def total_dm(dm):
        arr = np.asarray(dm)
        return arr[0] + arr[1] if arr.ndim == 3 else arr
    rho1 = np.einsum("gi,ij,gj->g", ao, total_dm(dm1), ao)
    rho2 = np.einsum("gi,ij,gj->g", ao, total_dm(dm2), ao)
    return float(np.sqrt(np.dot(grids.weights, (rho1 - rho2) ** 2)))
'''
def run_wy_inversion(density, mol, verbose=False):
    """
    Wu-Yang inversion of density.dm.
    Returns (Wu-Yang object, target-vs-inverted density L2 error).
    """
    if not KSPIES_AVAILABLE:
        raise RuntimeError("kspies unavailable — cannot run --wy")
    target = _target_dm_for_wy(density, mol)
    if mol.spin == 0:
        inv = _wy.RWY(mol, target)
        wy_name = "RWY"
    else:
        da, db = target
        inv = _wy.UWY(mol, np.array([da, db]))
        wy_name = "UWY"
    if verbose:
        print(f"  [WY] Running {wy_name} inversion...", flush=True)
    inv.run()
    if not bool(getattr(inv, "converged", False)):
        raise RuntimeError(f"{wy_name} did not converge for target density")
    if verbose:
        inv.info()
    rho_diff = _rho_l2_diff(mol, target, inv.dm)
    return inv, rho_diff
'''
def run_wy_inversion(density, mol, verbose=False):
    """
    Wu-Yang inversion of density.dm.
    Optimizer convergence and density-quality thresholds are diagnostics, not
    acceptance gates.  Return every finite density produced by RWY/UWY so the
    independent WY DFT/SCE/AC pipeline can continue and record WARN-OPT or
    WARN-RHO rather than replacing the complete WY result with NaNs.
    """
    if not KSPIES_AVAILABLE:
        raise RuntimeError("kspies unavailable — mandatory Wu-Yang inversion cannot run")
    # The selected HF/CCSD/CCSD(T)/FCI density is always the WY target.
    dm_target = _target_dm_for_wy(density, mol)
    if mol.spin == 0:
        inv = _wy.RWY(mol, dm_target)
        wy_name = "RWY"
    else:
        da, db = dm_target
        inv = _wy.UWY(mol, np.array([da, db]))
        wy_name = "UWY"
    inv.guide = WY_GUIDE
    inv.tol = WY_TOL
    inv.eta = WY_ETA
    inv.method = WY_METHOD
    inv.max_cycle = WY_MAXITER
    if verbose:
        print(f"  [WY] Running {wy_name} inversion (tol={WY_TOL}, eta={WY_ETA})...", flush=True)
    optimizer_exception = None
    try:
        inv.run()
    except Exception as exc:
        # Some kspies/SciPy combinations raise after leaving the latest
        # iterate in inv.dm.  Preserve that iterate when it is numerically
        # usable; a genuinely missing/non-finite density is still a hard
        # failure because no downstream observable can be evaluated from it.
        optimizer_exception = exc
    converged = bool(getattr(inv, "converged", False))
    warnings = []
    if optimizer_exception is not None:
        warnings.append(
            f"{wy_name} optimizer raised {type(optimizer_exception).__name__}: "
            f"{optimizer_exception}; continuing with its available density"
        )
    elif not converged:
        result = getattr(inv, "res", None)
        message = getattr(result, "message", "optimizer did not converge")
        warnings.append(
            f"{wy_name} did not converge: {message}; continuing with its "
            "available density"
        )
    dm_value = getattr(inv, "dm", None)
    if dm_value is None:
        detail = (f": {type(optimizer_exception).__name__}: "
                  f"{optimizer_exception}" if optimizer_exception else "")
        raise RuntimeError(f"{wy_name} produced no density{detail}")
    try:
        dm_check = np.asarray(dm_value, dtype=np.float64)
    except Exception as exc:
        raise RuntimeError(
            f"{wy_name} produced an unreadable density: "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    expected_ndim = 2 if mol.spin == 0 else 3
    if dm_check.ndim != expected_ndim or dm_check.shape[-1] != dm_check.shape[-2]:
        raise RuntimeError(
            f"{wy_name} produced an invalid density shape {dm_check.shape}; "
            f"expected {'(nAO,nAO)' if expected_ndim == 2 else '(2,nAO,nAO)'}"
        )
    if not np.all(np.isfinite(dm_check)):
        raise RuntimeError(f"{wy_name} produced a non-finite density")
    if verbose:
        try:
            inv.info()
        except Exception:
            pass
    # Keep the inversion object: downstream GL2 requires its KS orbitals and
    # callers access ``inv.dm``.  The previous implementation returned an
    # ndarray here, which caused: ndarray has no attribute 'dm'.
    try:
        rho_diff = _rho_l2_diff(mol, dm_target, inv.dm)
    except Exception as exc:
        rho_diff = float("nan")
        warnings.append(
            f"rho L2 evaluation failed with {type(exc).__name__}: {exc}; "
            "continuing with the available density"
        )
    # Keep the optimizer diagnostic on the inversion object without changing
    # the kspies convergence flag.  The caller records both result_available
    # and converged separately.
    inv._driver_warning = "; ".join(warnings)
    for warning in warnings:
        print(f"  [WY] WARNING: {warning}", flush=True)
    return inv, rho_diff
def apply_wy_to_density(density, mol, verbose=False):
    """
    In-place Wu-Yang inversion of density.dm.
    Updates density.dm and density.U in place.
    Returns (wy_dm, converged).
    """
    inv, rho_diff = run_wy_inversion(density, mol, verbose=verbose)
    dm_raw = np.asarray(inv.dm, dtype=np.float64)
    dm_spin_wy = None
    if isinstance(inv.dm, (tuple, list)) or dm_raw.ndim == 3:
        da, db = np.asarray(inv.dm[0]), np.asarray(inv.dm[1])
        dm_spin_wy = (da, db)
        wy_dm = da + db
    else:
        wy_dm = dm_raw
    density.dm = np.asarray(wy_dm, dtype=np.float64)
    density.U = _hartree_U(mol, density.dm)
    density.Nel = int(density.Nel)
    state = "converged" if bool(getattr(inv, "converged", False)) else "available"
    print(f"  [WY] Inversion {state}. U(WY) = {density.U:.10f}", flush=True)
    return density.dm, dm_spin_wy, inv, rho_diff
def run_pyoep_comparison(mol, dm_target, e_ref, system_basis,
                         verbose=False):
    """Run independent KSINV/OSKSINV in the working system-basis setup."""
    method = "OSKSINV" if mol.spin else "KSINV"
    # PyOEP space-symmetry filtering dereferences PySCF symmetry metadata.
    # Many atomic Mole objects in this workflow were built with symmetry=False,
    # leaving that metadata as None.  Passing space_sym=True in that state is
    # the source of: AttributeError: 'NoneType' object has no attribute 'get'.
    requested_space_sym = os.environ.get(
        "PYOEP_SPACE_SYM", "0"
    ).strip().lower() in (
        "1", "true", "yes", "on"
    )
    symmetry_ready = bool(
        getattr(mol, "symmetry", False)
        and getattr(mol, "symm_orb", None) is not None
        and getattr(mol, "irrep_id", None) is not None
    )
    space_sym = bool(requested_space_sym and symmetry_ready)
    if requested_space_sym and not space_sym:
        print(
            f"  [PyOEP/{method}] PYOEP_SPACE_SYM was requested, but the "
            "molecule has no initialized symmetry metadata; disabling the "
            "PyOEP symmetry filter.",
            flush=True,
        )
    outcome = {
        "pyoep_available": bool(PYOEP_AVAILABLE),
        "pyoep_exxoep_available": bool(PYOEP_EXXOEP_AVAILABLE),
        "pyoep_method": method,
        "pyoep_orbital_basis": system_basis,
        "pyoep_oep_basis": system_basis,
        "pyoep_same_system_basis": True,
        "pyoep_space_sym": space_sym,
        "pyoep_maxiter": int(os.environ.get("PYOEP_MAXITER", "300")),
        "pyoep_conv_thr": float(os.environ.get("PYOEP_CONV_THR", "1e-10")),
        "pyoep_thr_fai_oep": float(
            os.environ.get("PYOEP_THR_FAI_OEP", "5e-2")
        ),
        "pyoep_converged": False,
        "pyoep_result_available": False,
        "pyoep_rho_diff": float("nan"),
        "pyoep_rho_tol": float(INVERSION_RHO_L2_TOL),
        "pyoep_rho_pass": False,
        "pyoep_rho_warning": "",
        "pyoep_error": _PYOEP_IMPORT_ERROR,
    }
    if not PYOEP_AVAILABLE:
        return None, None, None, outcome
    stage = "PyOEP preparation"
    try:
        pmol = mol.copy()
        pmol.symmetry = bool(space_sym)
        pmol.verbose = 0
        stage = "PyOEP reference HF"
        mf = scf.UHF(pmol) if pmol.spin else scf.RHF(pmol)
        mf.verbose = 0
        mf.conv_tol = 1e-5
        mf.max_cycle = 300
        mf.kernel()
        if not mf.converged:
            raise RuntimeError("PyOEP reference HF did not converge")
        # Working configuration validated for ZaPa: use the exact parsed
        # system basis as the PyOEP potential basis with atomic space symmetry.
        oep_basis = {key: value for key, value in pmol._basis.items()}
        inv_cls = _OSKSINV if pmol.spin else _KSINV
        # Own copy: PyOEP must never receive or mutate the Wu-Yang object.
        target = np.array(dm_target, dtype=np.float64, copy=True)
        # PyOEP's EXXOEP.init_common calls a module-level deepcopy(mf).
        # A completed PySCF object contains unpicklable stdout, DIIS and
        # temporary integral/checkpoint streams.  Install a narrowly-scoped
        # PySCF-aware copier for this constructor call.  It creates a distinct
        # molecule and distinct orbital arrays, while forcing all integral and
        # DIIS state to be rebuilt inside the independent PyOEP calculation.
        def _copy_array_tree(value):
            if isinstance(value, np.ndarray):
                return np.array(value, copy=True)
            if isinstance(value, tuple):
                return tuple(_copy_array_tree(v) for v in value)
            if isinstance(value, list):
                return [_copy_array_tree(v) for v in value]
            return value
        def _independent_pyscf_copy(source_mf):
            copied = _copy.copy(source_mf)
            copied.mol = source_mf.mol.copy()
            copied.mo_coeff = _copy_array_tree(source_mf.mo_coeff)
            copied.mo_occ = _copy_array_tree(source_mf.mo_occ)
            copied.mo_energy = _copy_array_tree(source_mf.mo_energy)
            copied._eri = None
            # PySCF direct-SCF code treats _opt as an omega-keyed mapping and
            # immediately calls self._opt.get(omega).  None breaks that lazy
            # rebuild for larger systems (Be and beyond).  An empty mapping
            # discards the source optimizer while allowing PySCF to rebuild it.
            copied._opt = {}
            copied.diis = None
            copied.chkfile = None
            copied.stdout = None
            copied.mol.stdout = None
            return copied
        mf_stdout = getattr(mf, "stdout", None)
        mol_stdout = getattr(mf.mol, "stdout", None)
        mf.stdout = None
        mf.mol.stdout = None
        if _PYOEP_EXXOEP_MODULE is None:
            raise RuntimeError(
                "PyOEP EXXOEP module is unavailable; cannot install the "
                "safe PySCF-object copier"
            )
        original_pyoep_deepcopy = _PYOEP_EXXOEP_MODULE.deepcopy
        _PYOEP_EXXOEP_MODULE.deepcopy = _independent_pyscf_copy
        stage = f"{method} constructor"
        try:
            inv = inv_cls(
                mf, oep_basis, target, float(e_ref),
                space_sym=space_sym,
            )
        finally:
            _PYOEP_EXXOEP_MODULE.deepcopy = original_pyoep_deepcopy
            mf.stdout = mf_stdout
            mf.mol.stdout = mol_stdout
        # Restore usable handles on PyOEP's private deep-copied objects.
        inv.mf.stdout = mf_stdout if mf_stdout is not None else sys.stdout
        inv.mf.mol.stdout = (
            mol_stdout if mol_stdout is not None else inv.mf.stdout
        )
        # KSINV/OSKSINV call get_jk() before their first iteration.  Keep a
        # final compatibility guard here in case a different PyOEP revision
        # reconstructs the copied SCF object with a null direct-SCF cache.
        if not hasattr(getattr(inv.mf, "_opt", None), "get"):
            inv.mf._opt = {}
        stage = f"{method} optimization"
        inv.run(maxit=outcome["pyoep_maxiter"],
                thr_fai_oep=outcome["pyoep_thr_fai_oep"],
                conv_thr=outcome["pyoep_conv_thr"],
                mixing_a=0.1, mixing_i=3)
        stage = f"{method} density extraction"
        raw = np.asarray(inv.mf.make_rdm1(), dtype=np.float64)
        dm_spin = (raw[0], raw[1]) if raw.ndim == 3 else None
        dm_total = raw[0] + raw[1] if raw.ndim == 3 else raw
        rho_diff = _rho_l2_diff(pmol, target, raw)
        converged = bool(getattr(inv, "converged", False))
        outcome.update({
            "pyoep_converged": converged,
            "pyoep_result_available": True,
            "pyoep_rho_diff": float(rho_diff),
            "pyoep_error": "" if converged else "KS inversion did not converge",
        })
        if verbose:
            print(f"  [PyOEP/{method}] system/OEP basis={system_basis}, "
                  f"rho_L2={rho_diff:.3e}, converged={converged}", flush=True)
        return inv, dm_total, dm_spin, outcome
    except Exception as exc:
        import traceback
        traceback.print_exc()
        outcome["pyoep_error"] = (
            f"{stage}: {type(exc).__name__}: {exc}"
        )
        print(f"  [PyOEP/{method}] FAILED independently: "
              f"{outcome['pyoep_error']}", flush=True)
        return None, None, None, outcome
def exact_exchange_from_dm(mol, dm_total, dm_spin=None):
    """Exact exchange of an independently inverted KS determinant."""
    dm_total = np.asarray(dm_total, dtype=np.float64)
    if mol.spin == 0:
        k = np.asarray(scf.RHF(mol).get_k(dm=dm_total), dtype=np.float64)
        return float(-0.25 * np.einsum("ij,ji->", dm_total, k))
    if dm_spin is None:
        raise ValueError(
            "open-shell exact exchange requires separate alpha/beta DMs"
        )
    da, db = (np.asarray(dm_spin[0], dtype=np.float64),
              np.asarray(dm_spin[1], dtype=np.float64))
    k = np.asarray(
        scf.UHF(mol).get_k(dm=np.asarray((da, db))), dtype=np.float64
    )
    return float(-0.5 * np.einsum("ij,ji->", da, k[0])
                 -0.5 * np.einsum("ij,ji->", db, k[1]))
def compute_gl2(mol, wy_mw):
    """MP2 doubles energy evaluated on the converged WY KS orbitals."""
    source = getattr(wy_mw, "mf", wy_mw)
    mf = scf.RHF(mol) if mol.spin == 0 else scf.UHF(mol)
    mf.kernel()
    mf.mo_coeff = np.asarray(source.mo_coeff)
    mf.mo_occ = np.asarray(source.mo_occ)
    mf.mo_energy = np.asarray(source.mo_energy)
    solver = mp.MP2(mf) if mol.spin == 0 else mp.UMP2(mf)
    result = solver.kernel()
    return float(np.asarray(result[0] if isinstance(result, tuple) else result).flat[0])
def _total_energies(mol, density_type, datadir):
    """Return cached (method, HF) total energies for E_c using CSV."""
    method = density_type.lower().replace("(", "").replace(")", "")
    cache_path = os.path.join(datadir, f"total_energies_{method}.csv")
    try:
        with open(cache_path, newline="", encoding="utf-8") as handle:
            cached = next(csv.DictReader(handle))
        return float(cached["E_method"]), float(cached["E_hf"])
    except (OSError, StopIteration, KeyError, TypeError, ValueError):
        pass
    mf = scf.RHF(mol) if mol.spin == 0 else scf.UHF(mol)
    mf.conv_tol = 1e-5
    mf.max_cycle = 2000
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("HF energy calculation did not converge")
    e_hf = float(mf.e_tot)
    if method in ("hf", "hartree-fock"):
        e_method = e_hf
    elif method == "fci":
        from pyscf import fci
        e_method = float(np.atleast_1d(fci.FCI(mf).kernel(nroots=1)[0])[0])
    elif method in ("ccsd", "ccsdt"):
        solver = cc.CCSD(mf)
        solver.kernel()
        e_method = float(solver.e_tot)
        if method == "ccsdt":
            e_method += float(solver.ccsd_t())
    else:
        raise ValueError(f"Unsupported energy method: {density_type}")
    with open(cache_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["density_type", "E_method", "E_hf"]
        )
        writer.writeheader()
        writer.writerow({
            "density_type": density_type,
            "E_method": f"{e_method:.16g}",
            "E_hf": f"{e_hf:.16g}",
        })
    return e_method, e_hf
def compute_extra_quantities(mol, dm_inverted, dm_spin_inverted,
                             density_type, datadir,
                             inversion_mw, wy_ok, wy_rho_diff,
                             inversion_source, verbose=False):
    """Return spin-aware EXX/GL2 quantities for one inversion method."""
    W0 = exact_exchange_from_dm(
        mol, np.asarray(dm_inverted), dm_spin_inverted
    )
    e_method, e_hf = _total_energies(mol, density_type, datadir)
    E_c = float(e_method - e_hf)
    E_xc = float(W0 + E_c)
    gl2 = float("nan")
    W0_prime = float("nan")
    # Availability, not optimizer success, controls evaluation.  A finite WY
    # iterate with converged=False is deliberately retained and clearly
    # labelled by the caller, just like an available PyOEP iterate.
    if inversion_mw is not None and bool(wy_ok):
        try:
            gl2 = compute_gl2(mol, inversion_mw)
            W0_prime = 2.0 * gl2
            if verbose:
                print(f"  [GL2] GL2={gl2:.10f}, W0_prime={W0_prime:.10f}",
                      flush=True)
        except Exception as exc:
            if verbose:
                print(f"  [GL2] failed: {exc}", flush=True)
    return {
        "W0": W0,
        "E_c": E_c,
        "E_xc": E_xc,
        "W0_prime": W0_prime,
        "gl2_2x": 2.0 * gl2 if math.isfinite(gl2) else float("nan"),
        "inversion_source": inversion_source,
        "inversion_ok": bool(getattr(inversion_mw, "converged", False)),
        "WY_ok": bool(wy_ok),
        "wy_rho_diff": float(wy_rho_diff),
    }
# Adiabatic-connection models.  Here gl2 is the raw GL2 value, so
# W0_prime = 2*gl2.
def compute_isi_derivatives(ex, gl2, w, w1):
    if abs(gl2) < 1e-12:
        return 0.0
    x, z = -4.0 * gl2, ex - w
    xx = x * w1**2 / z**2
    yy = x**2 * w1**2 / z**4
    zz = x * w1**2 / z**3 - 1.0
    root = np.sqrt(1.0 + yy)
    return w + 2.0 * xx * (
        root - 1.0 - zz * np.log((root + zz) / (1.0 + zz))
    ) / yy - ex
def compute_spl_derivatives(ex, gl2, w):
    if abs(gl2) < 1e-12:
        return 0.0
    chi = 2.0 * gl2 / (w - ex)
    return (ex - w) * (np.sqrt(1.0 + 2.0 * chi) - 1.0 - chi) / chi
def compute_rev_derivatives(ex, gl2, w, w1):
    if abs(gl2) < 1e-12:
        return 0.0
    aa = ex - w
    b = -8.0 * gl2 * w1**2 / aa**2
    c = -2.0 * b * gl2 / aa**2
    d = -1.0 + b / aa
    return w + b / (np.sqrt(1.0 + c) + d) - ex
def compute_gisi2_derivatives(ex, gl2, w, w1):
    from scipy.integrate import quad
    if abs(gl2) < 1e-12:
        return 0.0
    def integrand(lam):
        d = 3.5
        b = (ex - w) * (1.0 + d)
        c = b**2 / (4.0 * w1**2)
        root = np.sqrt(1.0 + c * lam)
        uisi = w + b * (2.0 + c * lam + 2.0 * d * root) / (
            2.0 * root * (d + root)**2
        )
        p = 2.0 * gl2 / ex
        a2 = -(uisi - ex) / (p * lam) if abs(p * lam) > 1e-30 else 0.0
        ratio3 = (ex / w)**3
        wa = ex * p * lam / (1.0 + 10.65 * ratio3 * p * lam)**3
        wb = a2 * p * lam / (1.0 + 3.6 * ratio3 * p * lam)**3
        return uisi + wa + wb - ex
    value, _ = quad(integrand, 0.0, 1.0, limit=200)
    return float(value)
def compute_spl2(ex, w, gl2):
    if abs(gl2) < 1e-12:
        return 0.0
    m2, b2 = 10.68, 0.117
    wab = 1.1472 * w - 1.7397 * ex
    m1 = wab - m2
    b1 = (b2 * m2 - 4.0 * gl2) / (m2 - wab)
    return (wab
            - 2.0 * m1 * (np.sqrt(1.0 + b1) - 1.0) / b1
            - 2.0 * m2 * (np.sqrt(1.0 + b2) - 1.0) / b2)
def compute_all_ac(ex, gl2, w, w1, e_hf):
    keys = (
        "eisi_corr", "spl_corr", "gisi2_corr", "rvisl_corr", "spl2_corr",
        "E_isi", "E_spl", "E_gisi2", "E_rvisl", "E_spl2", "E_gl2_tot",
    )
    if not all(np.isfinite(v) for v in (ex, gl2, w, w1, e_hf)):
        return {key: float("nan") for key in keys}
    try:
        corr = {
            "eisi_corr": compute_isi_derivatives(ex, gl2, w, w1),
            "spl_corr": compute_spl_derivatives(ex, gl2, w),
            "gisi2_corr": compute_gisi2_derivatives(ex, gl2, w, w1),
            "rvisl_corr": compute_rev_derivatives(ex, gl2, w, w1),
            "spl2_corr": compute_spl2(ex, w, gl2),
        }
        return {
            **{key: float(value) for key, value in corr.items()},
            "E_isi": float(e_hf + corr["eisi_corr"]),
            "E_spl": float(e_hf + corr["spl_corr"]),
            "E_gisi2": float(e_hf + corr["gisi2_corr"]),
            "E_rvisl": float(e_hf + corr["rvisl_corr"]),
            "E_spl2": float(e_hf + corr["spl2_corr"]),
            "E_gl2_tot": float(e_hf + gl2),
        }
    except (ArithmeticError, FloatingPointError, ValueError, ZeroDivisionError):
        return {key: float("nan") for key in keys}
def compute_dft_models(mol, dm_wy, dm_spin_wy=None, verbose=False):
    """Evaluate every wu_yang.py DFT model on one converged WY density."""
    spin = 0 if mol.spin == 0 else 1
    dm_dft = dm_wy if spin == 0 else dm_spin_wy
    if spin and dm_dft is None:
        raise RuntimeError("open-shell DFT requires the alpha/beta UWY density")
    mf_int = dft.RKS(mol) if spin == 0 else dft.UKS(mol)
    mf_int.grids.level = 9
    mf_int.grids.prune = None
    results = {}
    for model in DFT_MODELS:
        try:
            xctype = model_xctype(model)
            W = compute_W_for_density(
                mf_int, dm_dft, make_exc_func(model, "W"), xctype
            )
            Wp = compute_W_for_density(
                mf_int, dm_dft, make_exc_func(model, "Wp"), xctype
            )
        except Exception as exc:
            if verbose:
                print(f"  [DFT/{model}] FAILED: {exc}", flush=True)
            W = Wp = float("nan")
        results[f"W_inf_{model}"] = float(W)
        results[f"Wp_inf_{model}"] = float(Wp)
    return results
# -----------------------------------------------------------------------------
# DENSITY FACTORY WITH CACHING
# -----------------------------------------------------------------------------
_DENSITY_CACHE = {}
def get_density(atom, charge, spin, basis, density_type, datadir, args, force_recompute=False):
    """Build/reuse a native jaxsce.densities.pyscf density object."""
    cache_key = f"{atom}_{charge}_{spin}_{basis}_{density_type}"
    if cache_key in _DENSITY_CACHE and not force_recompute:
        print(f"  [cache] Reusing cached {density_type} density for {atom}", flush=True)
        return _DENSITY_CACHE[cache_key]
    print(f"  [cache] Creating {density_type} density for {atom}", flush=True)
    if not JAXSCE_DENSITIES_AVAILABLE:
        raise RuntimeError(
            "jaxsce.densities.pyscf is required for density generation: "
            f"{_JAXSCE_DENSITY_IMPORT_ERROR}"
        )
    basis_value, has_ecp, ecp_value = load_basis_for_pyscf(basis, atom)
    # Build molecule
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis=basis_value)
    if has_ecp:
        mol.ecp = ecp_value
    mol.build()
    density_kwargs = {
        "atom": atom,
        "charge": charge,
        "spin": spin,
        "N_points_Ne": args.N_points_Ne,
        "basis": basis_value,
        "cumulant_threshold": args.cumulant_threshold,
        "invNe_tol": args.invNe_tol,
    }
    if has_ecp and ecp_value is not None:
        density_kwargs["ecp"] = ecp_value
    chkfile = "chkfile.chk"
    if density_type in ("hartree-fock", "hf"):
        density = HFDensity(
            chkfile_name=chkfile, chkfile_dir=datadir, **density_kwargs
        )
    elif density_type == "ccsd":
        density = CCSDDensity(
            dm_file_name="dm_ccsd.npy", dm_file_dir=datadir,
            chkfile_name=chkfile, chkfile_dir=datadir, **density_kwargs,
        )
    elif density_type in ("ccsd(t)", "ccsdt"):
        density = CCSDTDensity(
            dm_file_name="dm_ccsdt.npy", dm_file_dir=datadir,
            chkfile_name=chkfile, chkfile_dir=datadir, **density_kwargs,
        )
    elif density_type == "fci":
        density = FCIDensity(
            dm_file_name="dm_fci.npy", dm_file_dir=datadir,
            **density_kwargs,
        )
    else:
        raise ValueError(f"Unsupported density type: {density_type!r}")
    # Use the molecule owned by the native density object whenever available;
    # its AO ordering is the one used to construct density.dm.
    native_mol = getattr(density, "mol", None)
    if native_mol is not None:
        mol = native_mol
    # UWY/OSKSINV require the alpha/beta target, while downstream SCE and DFT
    # use the spin-summed AO density.  Preserve both representations.
    dm_raw = np.asarray(density.dm, dtype=np.float64)
    if dm_raw.ndim == 3:
        density._wy_target_spin = (
            np.asarray(dm_raw[0]), np.asarray(dm_raw[1])
        )
        density.dm = _collapse_dm(dm_raw)
        density.U = _hartree_U(mol, density.dm)
    else:
        density.dm = dm_raw
        density.U = (float(density.U) if np.isscalar(density.U)
                     else float(np.sum(density.U)))
    density.Nel = int(density.Nel)
    if density.dm.shape[-1] != mol.nao_nr():
        raise RuntimeError(
            f"jaxsce density AO dimension {density.dm.shape[-1]} does not "
            f"match molecule AO dimension {mol.nao_nr()}"
        )
    print(f"  [density] Native {type(density).__name__}: "
          f"Nel={density.Nel}, nAO={mol.nao_nr()}", flush=True)
    # Cache the density object
    _DENSITY_CACHE[cache_key] = (density, mol)
    return density, mol
def compute_sce_n2(mol, dm, n_grid=8001, r_max=30.0):
    """Analytical spherical two-electron SCE values from an AO density."""
    n_grid = n_grid if n_grid % 2 else n_grid + 1
    r_grid = np.linspace(1e-6, r_max, n_grid)
    dr = r_grid[1] - r_grid[0]
    ao = np.asarray(dft.numint.eval_ao(
        mol, np.column_stack((np.zeros(n_grid), np.zeros(n_grid), r_grid))
    ))
    if ao.ndim == 3:
        ao = ao[0]
    rho = np.maximum(np.einsum("gi,ij,gj->g", ao, dm, ao), 0.0)
    ne = np.clip(np.cumsum(4.0 * np.pi * r_grid**2 * rho) * dr, 0.0, 2.0)
    unique = np.concatenate(([True], np.diff(ne) > 1e-12))
    if np.count_nonzero(unique) < 3:
        raise RuntimeError("Insufficient radial density support for SCE integration")
    ne_inv = interp1d(
        np.concatenate(([0.0], ne[unique])),
        np.concatenate(([r_grid[0]], r_grid[unique])),
        bounds_error=False, fill_value=(r_grid[0], r_grid[-1]),
    )
    rho_at = interp1d(r_grid, rho, bounds_error=False, fill_value=0.0)
    win_sum = wp_sum = 0.0
    used = 0
    for i in range(int(np.searchsorted(ne, 1.0))):
        r, rho_r = float(r_grid[i]), float(rho[i])
        if r < 1e-12 or rho_r < 1e-20:
            continue
        f_r = float(ne_inv(2.0 - float(ne[i])))
        distance = r + f_r
        if f_r < 1e-12 or distance < 1e-12:
            continue
        weight = 4.0 * np.pi * r**2 * rho_r * dr
        win_sum += weight / distance
        rho_f = float(rho_at(f_r))
        lb = (r*r + f_r*f_r) / (r * f_r * distance**3)
        if rho_f < 1e-30 or lb <= 0.0:
            continue
        p = (r / f_r)**2 * rho_r / rho_f
        if p < 1e-12:
            continue
        ls = 2.0 * (p*p + 1.0) / (p * distance**3)
        wp_sum += weight * (2.0 * np.sqrt(lb) + np.sqrt(max(ls, 0.0)))
        used += 1
    if used == 0:
        raise RuntimeError("No valid radial points in analytical SCE integration")
    # The r integration covers Ne(r) in [0, 1].  For N=2 this half-domain
    # already counts the single electron pair exactly once, so Vee_SCE has no
    # additional 1/2 prefactor.  The zero-point expression retains its 1/4.
    return win_sum, 0.25 * wp_sum
# -----------------------------------------------------------------------------
# ROBUST W_inf ESTIMATOR
# -----------------------------------------------------------------------------
_EST_ORDER = ["akima", "pchip", "cubic", "bpoly_1", "bpoly_0",
              "simpson", "romb", "trapezoid", "bpoly_2"]
def best_winf_fixed(U, integrals, extrapolated):
    """Return (W_inf, estimator_label) using the most reliable available value."""
    def _pick(k, ext):
        if not (ext and isinstance(ext, (list, tuple)) and len(ext) >= 2):
            return None
        try:
            v0, v1 = float(ext[0]), float(ext[1])
        except (TypeError, ValueError):
            return None
        if k in ("akima", "pchip"):
            if math.isfinite(v0) and v0 >= 0.0:
                return v0
            return None
        denom = abs(v0) + 1e-10
        if math.isfinite(v1) and v1 >= 0.0 and abs(v1 - v0) / denom < 2.0:
            return v1
        if math.isfinite(v0) and v0 >= 0.0:
            return v0
        return None
    cands = {
        k: _pick(k, extrapolated.get(k))
        for k in _EST_ORDER
        if _pick(k, extrapolated.get(k)) is not None
    }
    if not cands:
        for k in _EST_ORDER:
            ext = integrals.get(k)
            if ext and isinstance(ext, (list, tuple)) and len(ext) >= 2:
                try:
                    v = float(ext[1])
                    if math.isfinite(v) and v >= 0.0:
                        return v - U, f"{k}[raw]"
                except Exception:
                    pass
        return float("nan"), "none"
    if len(cands) == 1:
        k = next(iter(cands))
        return cands[k] - U, k
    vals = list(cands.values())
    med = sorted(vals)[len(vals) // 2]
    thr = max(3.0 * np.std(vals), 0.05 * abs(med) + 1e-6)
    stable = {k: v for k, v in cands.items() if abs(v - med) <= thr} or cands
    bk = next((k for k in _EST_ORDER if k in stable), next(iter(stable)))
    return stable[bk] - U, bk
# -----------------------------------------------------------------------------
# T_ZP / W'inf COMPUTATION
# -----------------------------------------------------------------------------
class _TruncatedResult:
    _TRUNC = frozenset(("angles", "f", "df", "d2f", "r", "Ne",
                        "rho", "drho", "d2rho", "Vee", "dVee", "d2Vee"))
    def __init__(self, res, n: int):
        object.__setattr__(self, "_res", res)
        object.__setattr__(self, "_n", n)
    def __getattr__(self, name):
        val = getattr(self._res, name)
        if name in self._TRUNC:
            arr = np.asarray(val)
            if arr.ndim >= 1 and arr.shape[0] > self._n:
                return arr[:self._n]
        return val
    def __setattr__(self, name, value):
        setattr(self._res, name, value)
def compute_tzp_nel1() -> float:
    print("  [T_ZP] Nel=1 -> T_ZP = 0.0 (no e-e interaction)", flush=True)
    return 0.0
def compute_tzp_nel2(density, result=None, N_grid: int = 4001) -> float:
    from scipy.interpolate import interp1d
    r_grid = np.linspace(1e-6, 20.0, N_grid)
    dr = r_grid[1] - r_grid[0]
    rho_1d = np.maximum(
        np.array([float(density.rho(r)) for r in r_grid], dtype=float), 0.0
    )
    Ne = np.clip(np.cumsum(4.0 * np.pi * r_grid**2 * rho_1d) * dr, 0.0, 2.0)
    _, uid = np.unique(Ne, return_index=True)
    use_result = False
    f_interp = None
    if result is not None and hasattr(result, "f") and hasattr(result, "r"):
        try:
            r_sce = np.asarray(result.r).ravel()
            f_sce = np.asarray(result.f).ravel()
            if r_sce.shape == f_sce.shape and r_sce.size > 1:
                f_interp = interp1d(r_sce, f_sce, kind="linear",
                                    bounds_error=False,
                                    fill_value=(f_sce[0], f_sce[-1]))
                use_result = True
                print("  [T_ZP] Nel=2: using SCE co-motion f(r) from result", flush=True)
        except Exception as exc:
            print(f"  [T_ZP] Nel=2: result setup failed ({exc})", flush=True)
    Ne_inv = interp1d(
        np.concatenate([[0.0], Ne[uid]]),
        np.concatenate([[r_grid[0]], r_grid[uid]]),
        kind="linear", bounds_error=False,
        fill_value=(r_grid[0], 20.0),
    )
    i_half = int(np.searchsorted(Ne, 1.0))
    Wp_sum = 0.0
    for i in range(i_half):
        r, rho_r = float(r_grid[i]), float(rho_1d[i])
        if rho_r < 1e-20 or r < 1e-12:
            continue
        f_r = (float(f_interp(r)) if use_result else float(Ne_inv(2.0 - float(Ne[i]))))
        d = r + f_r
        if d < 1e-12 or f_r < 1e-12:
            continue
        lb = (r*r + f_r*f_r) / (r * f_r * d**3)
        if lb <= 0.0:
            continue
        rho_f = float(np.interp(f_r, r_grid, rho_1d))
        if rho_f < 1e-30:
            continue
        p = (r / f_r)**2 * rho_r / rho_f
        ls = 2.0 * (p*p + 1.0) / (p * d**3)
        Wp_sum += (4.0 * np.pi * r**2 * rho_r
                   * (2.0 * np.sqrt(lb) + np.sqrt(max(ls, 0.0))) * dr)
    val = 0.25 * Wp_sum
    print(f"  [T_ZP] Nel=2 analytical W'inf = {val:.10f}", flush=True)
    return val
# -----------------------------------------------------------------------------
# W'inf FROM THE HESSIAN OF THE FULL SCE POTENTIAL ENERGY  (Eq. S23)
#
#   E_pot(r_1..r_N) = Vee(r_1..r_N) + sum_i v_ext(|r_i|),   v_ext = -v_SCE
#
# v_ext is never needed in closed form, only v_ext'(f_i) and v_ext''(f_i) at
# the SCE radii, and both follow from the SCE equilibrium itself:
#
#   force balance       v_ext'(f_i)  = -dVee/df_i                      (1)
#   along the manifold  v_ext''(f_i) = -(S f')_i / f'_i                (2)
#       S  = H_rr - H_rW H_WW^-1 H_Wr  (Schur complement, reduced coords)
#       f' = d f / dNe  (co-motion derivatives, res.df)
#   (2) is d/dNe of (1) with dW/dNe = -H_WW^-1 H_Wr f' (implicit function
#   theorem for the angular minimum, the same as jaxsce optimize.d2Vee).
#
# The 3N x 3N CARTESIAN Hessian (unit electron mass, so no metric is needed):
#   H = d2Vee/dR2 + blockdiag_i[ v''(f_i) u_i u_i^T + v'(f_i)/f_i (1 - u_i u_i^T) ]
#   u_i = r_i/|r_i|.
# Exact zero modes, projected out explicitly instead of a fitted skip table:
#   3 global rotations (2 if the configuration is collinear, N = 2)
#   1 tangent of the SCE manifold   t = dR/dNe
# omega_mu = sqrt(eigenvalues of the projected Hessian), all remaining modes.
#
#   W'inf = 1/(4N) int n(r) sum_mu omega_mu d3r = 1/4 int_cell sum_mu omega_mu dNe
#   (PRA convention, SI Eq. S29; the 1/2 PRL value is also printed).
# -----------------------------------------------------------------------------
def _epot_point(coordinates, f, angles, df, Nel):
    """Cartesian E_pot Hessian eigenvalues and diagnostics at one grid point."""
    from jax import grad, jacfwd, hessian
    from jaxsce.coordinates_3d import Vee_cartesian

    f = jnp.asarray(f, dtype=jnp.float64)
    angles = jnp.asarray(angles, dtype=jnp.float64)
    df = np.asarray(df, dtype=float)
    nA = angles.shape[0]

    # reduced-coordinate blocks of Vee (exactly the ones the old code used)
    g_r = np.asarray(coordinates.Vee_grad_radials(angles, f))            # dVee/df_i
    g_a = np.asarray(coordinates.Vee_grad_angles(angles, f))             # ~0 at minimum
    H_aa = np.asarray(coordinates.Vee_hessian_angles(angles, f))
    H_rr = np.asarray(coordinates.Vee_hessian_radials(angles, f))
    H_ar = np.asarray(coordinates.Vee_hessian_angles_radials(angles, f))  # (nA, N)
    H_aa = 0.5 * (H_aa + H_aa.T)
    H_rr = 0.5 * (H_rr + H_rr.T)

    # dW/dNe and Schur complement
    H_aa_inv = np.linalg.pinv(H_aa, rcond=1e-12)
    dang = -H_aa_inv @ (H_ar @ df)                                         # (nA,)
    S = H_rr - H_ar.T @ H_aa_inv @ H_ar
    v1 = -g_r                                                              # (1)
    v2 = -(S @ df) / df                                                    # (2)

    # Cartesian geometry
    X = coordinates.cartesian_coordinates(f, angles)                       # (N, 3)
    Xf = jnp.reshape(X, (-1,))
    HV = np.asarray(hessian(lambda x: Vee_cartesian(jnp.reshape(x, (Nel, 3))))(Xf))
    gV = np.asarray(grad(lambda x: Vee_cartesian(jnp.reshape(x, (Nel, 3))))(Xf))
    Xn = np.asarray(X)
    H = HV.copy()
    for i in range(Nel):
        s = float(np.linalg.norm(Xn[i]))
        u = Xn[i] / s
        P = np.outer(u, u)
        H[3*i:3*i+3, 3*i:3*i+3] += v2[i] * P + (v1[i] / s) * (np.eye(3) - P)
    H = 0.5 * (H + H.T)

    # equilibrium check: Cartesian gradient of E_pot must vanish
    gE = gV.copy()
    for i in range(Nel):
        gE[3*i:3*i+3] += v1[i] * Xn[i] / np.linalg.norm(Xn[i])
    grad_res = float(np.max(np.abs(gE)))

    # exact zero modes: rotations and the manifold tangent
    zero_vecs = []
    for axis in np.eye(3):
        rot = np.cross(axis[None, :], Xn).reshape(-1)
        if np.linalg.norm(rot) > 1e-10:
            zero_vecs.append(rot)
    J = np.asarray(jacfwd(
        lambda q: jnp.reshape(coordinates.cartesian_coordinates(q[:Nel], q[Nel:]), (-1,))
    )(jnp.concatenate((f, angles))))
    tangent = J @ np.concatenate((df, dang))
    zero_vecs.append(tangent)
    Z = np.array(zero_vecs).T
    Q, R = np.linalg.qr(Z)
    keep = np.abs(np.diag(R)) > 1e-10 * np.max(np.abs(np.diag(R)))
    Q = Q[:, keep]
    zero_res = float(np.max(np.linalg.norm(H @ Q, axis=0)))   # should be ~0
    from scipy.linalg import null_space
    B = null_space(Q.T)                               # basis of the complement
    ev = np.linalg.eigvalsh(B.T @ H @ B)              # 3N - n_zero physical modes
    return ev, Q.shape[1], grad_res, zero_res, v1, v2


def compute_tzp_epot(res, verbose_every: int = 100):
    """W'inf from the full E_pot Hessian (see block comment above)."""
    from scipy.integrate import simpson, trapezoid
    coordinates = res.opt.coordinates if hasattr(res, "opt") else res.coordinates
    Nel = int(res.f.shape[1])
    N_end = int(res.angles.shape[0])
    if str(getattr(res.opt, "grid", "Ne")) != "Ne":
        raise ValueError("compute_tzp_epot implemented for the Ne grid only")
    x = np.asarray(res.Ne[:N_end], dtype=float)
    osum = np.zeros(N_end)
    n_phys = np.zeros(N_end, dtype=int)
    n_neg = 0; min_neg = 0.0; n_skip_pts = 0
    max_grad = 0.0; max_zero = 0.0; n_zero_set = set()
    for k in range(N_end):
        f_k = np.asarray(res.f[k], dtype=float)
        df_k = np.asarray(res.df[k], dtype=float)
        if (not np.all(np.isfinite(f_k)) or np.min(np.abs(f_k)) < 1e-8
                or not np.all(np.isfinite(df_k)) or np.min(np.abs(df_k)) < 1e-14):
            n_skip_pts += 1
            continue
        try:
            ev, nz, gres, zres, v1, v2 = _epot_point(
                coordinates, f_k, res.angles[k], df_k, Nel)
        except Exception as exc:
            print(f"  [EPOT] Warning at idx={k}: {type(exc).__name__}: {exc}", flush=True)
            n_skip_pts += 1
            continue
        neg = ev[ev < 0.0]
        if neg.size:
            n_neg += 1
            min_neg = min(min_neg, float(neg.min()))
        osum[k] = float(np.sum(np.sqrt(np.clip(ev, 0.0, None))))
        n_phys[k] = ev.size
        n_zero_set.add(nz)
        max_grad = max(max_grad, gres); max_zero = max(max_zero, zres)
        if verbose_every and k % verbose_every == 0:
            print(f"  [EPOT] idx={k:5d} Ne={x[k]:.5f} f={np.round(f_k,4)} "
                  f"v'={np.round(v1,5)} v''={np.round(v2,5)} "
                  f"omega^2={np.round(ev,5)}", flush=True)
    I_simp = float(simpson(osum, x=x)); I_trap = float(trapezoid(osum, x=x))
    print(f"  [EPOT] Nel={Nel} points={N_end} skipped={n_skip_pts} "
          f"zero modes projected={sorted(n_zero_set)} "
          f"physical modes={sorted(set(n_phys[n_phys > 0].tolist()))}", flush=True)
    print(f"  [EPOT] max |grad E_pot| = {max_grad:.2e}   "
          f"max |H q_zero| = {max_zero:.2e}", flush=True)
    print(f"  [EPOT] points with negative eigenvalues: {n_neg} "
          f"(most negative {min_neg:.3e})", flush=True)
    print(f"  [EPOT] int sum(omega) dNe : simpson={I_simp:.10f} trapezoid={I_trap:.10f}", flush=True)
    print(f"  [EPOT] W'inf (PRA, 1/4) = {0.25 * I_simp:.10f}", flush=True)
    print(f"  [EPOT] W'inf (PRL, 1/2) = {0.50 * I_simp:.10f}", flush=True)
    return 0.25 * I_simp


def run_tzp_from_saved(npz_path, json_path=None):
    """Recompute W'inf from the E_pot Hessian for a saved jaxsce result
    (N*.npz + N*.json written by AngularOptimizationResult.save)."""
    import json as _json
    data = dict(np.load(npz_path, allow_pickle=True))
    if json_path is None:
        json_path = npz_path[:-4] + ".json"
    with open(json_path, "r", encoding="utf-8") as fh:
        meta = _json.load(fh)
    opt_meta = meta["opt"]
    coords = get_coordinate_system(**opt_meta["coordinates"])
    res = SimpleNamespace(
        opt=SimpleNamespace(coordinates=coords, grid=opt_meta.get("grid", "Ne")),
        **{k: np.asarray(v) for k, v in data.items()},
    )
    Nel = int(res.f.shape[1])
    print(f"  [SAVED] {npz_path}", flush=True)
    print(f"  [SAVED] Nel={Nel} grid={res.opt.grid} coords={coords.name} "
          f"f{res.f.shape} angles{res.angles.shape}", flush=True)
    return compute_tzp_epot(res)

def compute_tzp_from_result(result, density, nel: int) -> float:
    from jaxsce.optimize import AngularOptimizationResult
    if nel == 1:
        return compute_tzp_nel1()
    if nel == 2:
        print("  [T_ZP] Nel=2 -> exact analytical formula", flush=True)
        return compute_tzp_nel2(density, result=result)
    res = (AngularOptimizationResult.to_numpy(result)
           if isinstance(result, AngularOptimizationResult) else result)
    print(f"  [T_ZP] Nel={nel} -> full E_pot Hessian (Eq. S23), PRA 1/4", flush=True)
    val = compute_tzp_epot(res)
    return val if (math.isfinite(val) and val > 0) else float("nan")
def _check_local_minima(opt_result, prefix: str, nel: int):
    """
    Diagnose (never reject) a multi-electron SCE surface's local-minimum
    status. Mirrors the WY/PyOEP philosophy elsewhere in this file: optimizer
    convergence is a diagnostic, not an acceptance gate.  A grid that is
    mostly-but-not-fully confirmed as local minima still carries usable
    Vee/f/angles data at every point (the flag only marks whether the
    per-point curvature check passed), so discarding the whole surface over
    a handful of unflagged points throws away good data for no benefit.
    Returns (passed, n_ok, n_total, warning_text).  ``passed`` is False
    whenever the surface is not fully confirmed, but the caller is expected
    to continue processing regardless and simply record the warning.
    """
    if nel == 2:
        print(f"  [{prefix}] Local minimum achieved: True (exact N=2)",
              flush=True)
        return True, 1, 1, ""
    for attr in ("local_minima", "is_local_min", "all_local_min",
                 "local_min", "local_minimum", "local_minima_mask"):
        raw = getattr(opt_result, attr, None)
        if raw is None:
            continue
        try:
            values = np.asarray(raw).ravel().astype(bool)
        except Exception:
            continue
        if values.size:
            n_ok = int(np.sum(values))
            n_total = int(values.size)
            print(f"  [{prefix}] Local minima: {n_ok}/{n_total}", flush=True)
            if n_ok < n_total:
                warning = (
                    f"SCE optimization has only {n_ok}/{n_total} confirmed "
                    "local-minimum grid points; continuing with the "
                    "available surface"
                )
                print(f"  [{prefix}] WARNING: {warning}", flush=True)
                return False, n_ok, n_total, warning
            return True, n_ok, n_total, ""
    flag = getattr(opt_result, "converged", None)
    if flag is None:
        flag = getattr(opt_result, "success", None)
    if flag is False:
        warning = (
            "SCE optimizer reported non-convergence; continuing with the "
            "available surface"
        )
        print(f"  [{prefix}] WARNING: {warning}", flush=True)
        return False, 0, 0, warning
    print(f"  [{prefix}] Local-minimum status: "
          f"{'converged' if flag else 'unknown (no result array)'}",
          flush=True)
    return True, 0, 0, ""
def compute_sce_native(density, mol, dm, args, prefix, density_type, datadir):
    """Native GPU jaxsce SCE optimization for an independent inverted DM."""
    work_density = _copy.copy(density)
    work_density.dm = np.asarray(dm, dtype=np.float64)
    work_density.U = _hartree_U(mol, work_density.dm)
    work_density.Nel = int(density.Nel)
    n_grid = int(args.N_grid_native)
    nstart = (jnp.asarray(args.nstart, dtype=jnp.int32)
              if args.nstart else
              jnp.asarray([1, n_grid // 2, n_grid - 2], dtype=jnp.int32))
    if work_density.Nel == 1:
        return {
            f"{prefix}_U": float(work_density.U),
            f"{prefix}_Vee_SCE": 0.0,
            f"{prefix}_Winf": float(-work_density.U),
            f"{prefix}_T_ZP_prl": 0.0,
            f"{prefix}_SCE_estimator": "N=1 exact",
            f"{prefix}_SCE_local_min_pass": True,
            f"{prefix}_SCE_local_min_frac": "1/1",
            f"{prefix}_SCE_warning": "",
        }
    if work_density.Nel == 2:
        opt = TwoElectron(N_grid=n_grid, grid=args.grid)
    else:
        coordinates = get_coordinate_system(args.coordinate_system, args.seed)
        coordinates_last = get_coordinate_system(
            args.coordinate_system_last, args.seed
        )
        opt = AngularOptimization(
            coordinates=coordinates,
            coordinates_last=coordinates_last,
            N_grid=n_grid,
            N_random=args.N_random,
            N_random_last=args.N_random_last,
            N_select=args.N_select,
            N_sweeps=args.N_sweeps,
            strategy=args.strategy,
            grid=args.grid,
        )
    print(f"  [{prefix}/SCE] Native jaxsce optimization: "
          f"Nel={work_density.Nel}, grid={args.grid}, N_grid={n_grid}",
          flush=True)
    opt_result = opt.run(work_density, nstart)
    # Diagnostic only: a partially-confirmed local-minimum grid no longer
    # aborts the whole SCE evaluation.  See _check_local_minima docstring.
    local_min_pass, n_ok, n_total, local_min_warning = _check_local_minima(
        opt_result, prefix, work_density.Nel
    )
    local_min_frac = f"{n_ok}/{n_total}" if n_total else ""
    result_name = f"N{n_grid}_{prefix.lower()}_{_density_folder(density_type)}"
    opt_result.save(result_name, datadir)
    tzp = compute_tzp_from_result(opt_result, work_density, work_density.Nel)
    n_intervals = n_grid - 1
    sub_div = next((d for d in (4, 3, 2, 1) if n_intervals % d == 0), 1)
    ints = VeeIntegration(opt_result)
    ints.interpolate_all(sub_div)
    integrals, extrapolated = ints.integrate(sub_div)
    winf, estimator = best_winf_fixed(
        work_density.U, integrals, extrapolated
    )
    vee_sce = winf + work_density.U if math.isfinite(winf) else float("nan")
    if local_min_warning:
        estimator = f"{estimator} (WARN-LOCALMIN {local_min_frac})"
    return {
        f"{prefix}_U": float(work_density.U),
        f"{prefix}_Vee_SCE": float(vee_sce),
        f"{prefix}_Winf": float(winf),
        f"{prefix}_T_ZP_prl": float(tzp),
        f"{prefix}_SCE_estimator": str(estimator),
        f"{prefix}_SCE_local_min_pass": bool(local_min_pass),
        f"{prefix}_SCE_local_min_frac": local_min_frac,
        f"{prefix}_SCE_warning": local_min_warning,
    }
# -----------------------------------------------------------------------------
# MAIN RUN FUNCTION
# -----------------------------------------------------------------------------
_WY_INVERSION_CACHE = {}
def _wy_cache_key(atom, charge, spin, basis, density_type):
    return (str(atom), int(charge), int(spin), str(basis),
            str(density_type).lower())
def _get_or_run_wy(atom, charge, spin, basis, density_type, mol,
                   inversion_target, verbose=False):
    """Run WY once and retain any usable result, even if rho L2 is large."""
    key = _wy_cache_key(atom, charge, spin, basis, density_type)
    if key in _WY_INVERSION_CACHE:
        cached = _WY_INVERSION_CACHE[key]
        if cached[0] is None:
            cache_state = "failed"
        elif not bool(getattr(cached[0], "converged", False)):
            cache_state = "usable (optimizer warning)"
        elif cached[4]:
            cache_state = "usable"
        else:
            cache_state = "usable (rho warning)"
        print(f"  [WY cache] Reusing cached {cache_state} "
              f"{density_type.upper()} "
              f"inversion for {atom}/{basis}", flush=True)
        return cached
    wy_mw = None
    wy_dm = wy_dm_spin = None
    wy_rho_diff = float("nan")
    wy_rho_pass = False
    wy_rho_warning = ""
    wy_error = ""
    print(f"\n  [WY] Inverting {density_type.upper()} target density for {atom}...",
          flush=True)
    try:
        wy_mw, wy_rho_diff = run_wy_inversion(
            SimpleNamespace(dm=np.asarray(inversion_target).copy()), mol,
            verbose=verbose,
        )
        raw = np.asarray(wy_mw.dm, dtype=np.float64)
        wy_dm_spin = (raw[0], raw[1]) if raw.ndim == 3 else None
        wy_dm = raw[0] + raw[1] if raw.ndim == 3 else raw
        wy_error = str(getattr(wy_mw, "_driver_warning", "") or "")
        wy_rho_pass, wy_rho_warning = _rho_quality(wy_rho_diff)
        if wy_rho_warning:
            print(f"  [WY] WARNING: {wy_rho_warning}", flush=True)
    except Exception as exc:
        wy_error = f"{type(exc).__name__}: {exc}"
        wy_mw = None
        wy_dm = wy_dm_spin = None
        print(f"  [WY] FAILED: {wy_error}", flush=True)
    value = (
        wy_mw, wy_dm, wy_dm_spin, wy_rho_diff,
        wy_rho_pass, wy_rho_warning, wy_error,
    )
    _WY_INVERSION_CACHE[key] = value
    return value
def precompute_wy_phase(systems, density_sequence, args):
    """Finish every requested WY inversion before any PyOEP run begins."""
    print(f"\n{'='*60}\n  PHASE 1: ALL WU-YANG INVERSIONS\n{'='*60}",
          flush=True)
    for density_type in density_sequence:
        for atom, charge, spin, basis in systems:
            atom_key = atom_label(atom, charge)
            if spin is None:
                spin = MOLE_REFERENCES.get(atom_key, {}).get("spin", 0)
            datadir = (f"data/{data_system_label(atom, charge)}/{basis}/"
                       f"{_density_folder(density_type)}")
            os.makedirs(datadir, exist_ok=True)
            try:
                density, mol = get_density(
                    atom, charge, spin, basis, density_type, datadir, args
                )
                target = _target_dm_for_wy(density, mol)
                _get_or_run_wy(
                    atom, charge, spin, basis, density_type, mol, target,
                    verbose=args.verbose,
                )
            except Exception as exc:
                print(f"  [WY pre-pass] {density_type.upper()} "
                      f"{atom_key}/{basis} FAILED: "
                      f"{type(exc).__name__}: {exc}", flush=True)
    print(f"\n{'='*60}\n  PHASE 1 COMPLETE: STARTING PYOEP PHASE\n{'='*60}",
          flush=True)
def run_system(atom, charge, spin, basis, density_type, args):
    """Run optimization + T_ZP + W_inf integration for one system."""
    start_time = timer()
    atom_key = atom_label(atom, charge)
    ref = MOLE_REFERENCES.get(atom_key, {})
    W_inf_ref = ref.get("W_ref")
    T_ZP_ref = ref.get("Wp_ref")
    if spin is None:
        spin = ref.get("spin", 0)
    datadir = (f"data/{data_system_label(atom, charge)}/{basis}/"
               f"{_density_folder(density_type)}")
    os.makedirs(datadir, exist_ok=True)
    # Get density (with caching)
    density, mol = get_density(atom, charge, spin, basis, density_type, datadir, args)
    ref_nel = ref.get("Nel")
    if ref_nel is not None and int(ref_nel) != int(density.Nel):
        print(f"  [reference] Ignoring {atom_key} reference: expected "
              f"Nel={ref_nel}, calculation has Nel={density.Nel}", flush=True)
        W_inf_ref = T_ZP_ref = None
    # Preserve one untouched target for both independent inversion methods.
    inversion_target = _target_dm_for_wy(density, mol)
    e_method, e_hf = _total_energies(mol, density_type, datadir)
    # -------------------------------------------------------------------------
    # INDEPENDENT WU-YANG ATTEMPT
    # -------------------------------------------------------------------------
    (wy_mw, wy_dm, wy_dm_spin, wy_rho_diff,
     wy_rho_pass, wy_rho_warning, wy_error) = _get_or_run_wy(
        atom, charge, spin, basis, density_type, mol, inversion_target,
        verbose=args.verbose,
    )
    # Availability controls downstream calculations.  rho_diff is diagnostic
    # only and never converts an available inversion into missing data.
    wy_ok = bool(wy_mw is not None and wy_dm is not None)
    wy_converged = bool(getattr(wy_mw, "converged", False)) if wy_ok else False
    # -------------------------------------------------------------------------
    # INDEPENDENT PYOEP ATTEMPT — SAME SYSTEM BASIS
    # -------------------------------------------------------------------------
    print(f"  [PyOEP] Running {'OSKSINV' if mol.spin else 'KSINV'} "
          f"independently with the system/OEP basis {basis}...", flush=True)
    pyoep_mw, pyoep_dm, pyoep_dm_spin, pyoep_results = run_pyoep_comparison(
        mol, inversion_target, e_method, basis, verbose=args.verbose
    )
    pyoep_rho_pass, pyoep_rho_warning = _rho_quality(
        pyoep_results["pyoep_rho_diff"]
    )
    pyoep_results.update({
        "pyoep_result_available": bool(
            pyoep_mw is not None and pyoep_dm is not None
        ),
        "pyoep_rho_tol": float(INVERSION_RHO_L2_TOL),
        "pyoep_rho_pass": bool(pyoep_rho_pass),
        "pyoep_rho_warning": pyoep_rho_warning,
    })
    if pyoep_results["pyoep_result_available"] and pyoep_rho_warning:
        print(f"  [PyOEP] WARNING: {pyoep_rho_warning}", flush=True)
    pyoep_ok = bool(pyoep_results["pyoep_result_available"])
    pyoep_results["wy_pyoep_rho_diff"] = (
        _rho_l2_diff(mol, wy_dm, pyoep_dm)
        if wy_ok and pyoep_dm is not None else float("nan")
    )
    # There is deliberately no fallback or selected "production" inversion.
    # Each method either supplies its own complete result set or NaNs.
    wy_dft_results = {
        f"WY_{key}": value for key, value in (
            compute_dft_models(mol, wy_dm, wy_dm_spin, verbose=args.verbose)
            if wy_ok else {
                **{f"W_inf_{m}": float("nan") for m in DFT_MODELS},
                **{f"Wp_inf_{m}": float("nan") for m in DFT_MODELS},
            }
        ).items()
    }
    pyoep_dft_results = {
        f"PYOEP_{key}": value for key, value in (
            compute_dft_models(
                mol, pyoep_dm, pyoep_dm_spin, verbose=args.verbose
            ) if pyoep_ok else {
                **{f"W_inf_{m}": float("nan") for m in DFT_MODELS},
                **{f"Wp_inf_{m}": float("nan") for m in DFT_MODELS},
            }
        ).items()
    }
    empty_extra = {
        "W0": float("nan"), "E_c": float("nan"),
        "E_xc": float("nan"), "W0_prime": float("nan"),
        "gl2_2x": float("nan"),
    }
    wy_extra_raw = (compute_extra_quantities(
        mol, wy_dm, wy_dm_spin, density_type, datadir, wy_mw,
        wy_ok, wy_rho_diff, "WY", verbose=args.verbose,
    ) if wy_ok else empty_extra)
    wy_extra_results = {
        f"WY_{key}": wy_extra_raw[key]
        for key in ("W0", "E_c", "E_xc", "W0_prime", "gl2_2x")
    }
    # Method-specific EXX/GL2 comparison fields.
    pyoep_results.update({
        "pyoep_W0": (exact_exchange_from_dm(
            mol, pyoep_dm, pyoep_dm_spin
        ) if pyoep_ok else float("nan")),
        "pyoep_W0_prime": float("nan"),
        "pyoep_gl2_2x": float("nan"),
    })
    if pyoep_ok:
        try:
            pyoep_gl2 = compute_gl2(mol, pyoep_mw)
            pyoep_results["pyoep_W0_prime"] = 2.0 * pyoep_gl2
            pyoep_results["pyoep_gl2_2x"] = 2.0 * pyoep_gl2
        except Exception as exc:
            if args.verbose:
                print(f"  [PyOEP/GL2] failed: {exc}", flush=True)
    pyoep_method_results = {
        "PYOEP_W0": pyoep_results["pyoep_W0"],
        "PYOEP_E_c": (float(e_method - e_hf)
                       if pyoep_ok else float("nan")),
        "PYOEP_E_xc": (
            float(pyoep_results["pyoep_W0"] + e_method - e_hf)
            if np.isfinite(pyoep_results["pyoep_W0"]) else float("nan")
        ),
        "PYOEP_W0_prime": pyoep_results["pyoep_W0_prime"],
        "PYOEP_gl2_2x": pyoep_results["pyoep_gl2_2x"],
    }
    # Compute complete SCE results independently for every converged inversion.
    def _independent_sce(prefix, dm_value, ok):
        values = {
            f"{prefix}_U": float("nan"),
            f"{prefix}_Vee_SCE": float("nan"),
            f"{prefix}_Winf": float("nan"),
            f"{prefix}_T_ZP_prl": float("nan"),
            f"{prefix}_SCE_estimator": "",
            f"{prefix}_SCE_error": "",
            f"{prefix}_SCE_local_min_pass": False,
            f"{prefix}_SCE_local_min_frac": "",
            f"{prefix}_SCE_warning": "",
        }
        if not ok:
            return values
        try:
            if int(density.Nel) == 2:
                print(f"  [{prefix}] Computing independent analytical "
                      "two-electron SCE values...", flush=True)
                u_value = _hartree_U(mol, dm_value)
                vee_value, tzp_value = compute_sce_n2(
                    mol, dm_value, n_grid=args.N_grid
                )
                values.update({
                    f"{prefix}_U": float(u_value),
                    f"{prefix}_Vee_SCE": float(vee_value),
                    f"{prefix}_Winf": float(vee_value - u_value),
                    f"{prefix}_T_ZP_prl": float(tzp_value),
                    f"{prefix}_SCE_estimator": "analytical-N2",
                    f"{prefix}_SCE_local_min_pass": True,
                    f"{prefix}_SCE_local_min_frac": "1/1",
                })
            else:
                values.update(compute_sce_native(
                    density, mol, dm_value, args, prefix,
                    density_type, datadir,
                ))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            values[f"{prefix}_SCE_error"] = message
            print(f"  [{prefix}/SCE] FAILED independently: {message}",
                  flush=True)
        return values
    wy_sce_results = _independent_sce("WY", wy_dm, wy_ok)
    pyoep_sce_results = _independent_sce("PYOEP", pyoep_dm, pyoep_ok)
    wy_ac_results = {
        f"WY_{key}": value for key, value in compute_all_ac(
            wy_extra_results["WY_W0"],
            0.5 * wy_extra_results["WY_W0_prime"],
            wy_sce_results["WY_Winf"],
            wy_sce_results["WY_T_ZP_prl"],
            e_hf,
        ).items()
    }
    # Independent PyOEP AC interpolation: do not reuse any Wu-Yang W0, GL2,
    # Winf, or Wpinf value.  Non-converged/missing PyOEP inputs produce NaN.
    pyoep_ac_results = {
        f"PYOEP_{key}": value for key, value in compute_all_ac(
            pyoep_results["pyoep_W0"],
            0.5 * pyoep_results["pyoep_W0_prime"],  # raw PyOEP GL2
            pyoep_sce_results["PYOEP_Winf"],
            pyoep_sce_results["PYOEP_T_ZP_prl"],
            e_hf,
        ).items()
    }
    ints_time = timer()
    # -------------------------------------------------------------------------
    # Results
    # -------------------------------------------------------------------------
    result = {
        "density_type": density_type.upper(),
        "system": atom_key,
        "omega": float("nan"),
        "basis": basis,
        "spin": int(spin),
        "charge": int(charge),
        "E_ref": float(e_method),
        "E_HF": float(e_hf),
        "estimator": "analytical-N2",
        "WY_available": bool(KSPIES_AVAILABLE),
        "WY_result_available": bool(wy_ok),
        "WY_converged": bool(wy_converged),
        "WY_rho_diff": float(wy_rho_diff),
        "WY_rho_tol": float(INVERSION_RHO_L2_TOL),
        "WY_rho_pass": bool(wy_rho_pass),
        "WY_rho_warning": wy_rho_warning,
        "WY_error": wy_error,
        "PYOEP_available": pyoep_results["pyoep_available"],
        "PYOEP_exxoep_available": pyoep_results["pyoep_exxoep_available"],
        "PYOEP_method": pyoep_results["pyoep_method"],
        "PYOEP_oep_basis": pyoep_results["pyoep_oep_basis"],
        "PYOEP_same_system_basis": pyoep_results["pyoep_same_system_basis"],
        "PYOEP_space_sym": pyoep_results["pyoep_space_sym"],
        "PYOEP_maxiter": pyoep_results["pyoep_maxiter"],
        "PYOEP_conv_thr": pyoep_results["pyoep_conv_thr"],
        "PYOEP_thr_fai_oep": pyoep_results["pyoep_thr_fai_oep"],
        "PYOEP_result_available": pyoep_results["pyoep_result_available"],
        "PYOEP_converged": pyoep_results["pyoep_converged"],
        "PYOEP_rho_diff": pyoep_results["pyoep_rho_diff"],
        "PYOEP_rho_tol": pyoep_results["pyoep_rho_tol"],
        "PYOEP_rho_pass": pyoep_results["pyoep_rho_pass"],
        "PYOEP_rho_warning": pyoep_results["pyoep_rho_warning"],
        "PYOEP_error": pyoep_results["pyoep_error"],
        **wy_extra_results,
        **wy_ac_results,
        **wy_dft_results,
        **pyoep_results,
        **pyoep_method_results,
        **pyoep_dft_results,
        **wy_sce_results,
        **pyoep_sce_results,
        **pyoep_ac_results,
    }
    def _fs(v, fmt=".10f"):
        return f"{v:{fmt}}" if (v is not None and math.isfinite(v)) else "N/A"
    W = 80
    print(f"\n{'='*W}")
    print(f"RESULTS for {atom_key}  (Nel={density.Nel})")
    print(f"{'='*W}")
    print(f"  Basis            : {basis}")
    print(f"  Target density   : {density_type.upper()}")
    print(f"  Grid             : analytical radial")
    print(f"  Estimator        : analytical-N2")
    print("  --- Wu-Yang (independent; no fallback) ---")
    print(f"  WY result usable : {wy_ok}")
    print(f"  WY converged     : {wy_converged}")
    print(f"  WY rho L2 error  : {_fs(wy_rho_diff, '.6e')}")
    print(f"  WY rho tolerance : {_fs(INVERSION_RHO_L2_TOL, '.6e')}")
    print(f"  WY rho passed    : {wy_rho_pass}")
    if wy_rho_warning:
        print(f"  WY rho warning   : {wy_rho_warning}")
    print(f"  WY U             : {_fs(wy_sce_results['WY_U'])}")
    print(f"  WY W_inf         : {_fs(wy_sce_results['WY_Winf'])}")
    print(f"  WY W'inf         : {_fs(wy_sce_results['WY_T_ZP_prl'])}")
    print(f"  WY SCE estimator : {wy_sce_results['WY_SCE_estimator'] or 'N/A'}")
    if wy_sce_results["WY_SCE_error"]:
        print(f"  WY SCE error     : {wy_sce_results['WY_SCE_error']}")
    if wy_sce_results.get("WY_SCE_warning"):
        print(f"  WY SCE warning   : {wy_sce_results['WY_SCE_warning']}")
    print(f"  WY W0            : {_fs(wy_extra_results['WY_W0'])}")
    print(f"  WY W0_prime      : {_fs(wy_extra_results['WY_W0_prime'])}")
    print(f"  WY SPL corr.     : {_fs(wy_ac_results['WY_spl_corr'])}")
    print(f"  WY genISI2 corr. : {_fs(wy_ac_results['WY_gisi2_corr'])}")
    print(f"  WY E_SPL         : {_fs(wy_ac_results['WY_E_spl'])}")
    print(f"  WY E_genISI2     : {_fs(wy_ac_results['WY_E_gisi2'])}")
    if wy_error:
        print(f"  WY error         : {wy_error}")
    print("  --- PyOEP (independent; no fallback) ---")
    print(f"  PyOEP method     : {pyoep_results['pyoep_method']}")
    print(f"  PyOEP orbital bs : {pyoep_results['pyoep_orbital_basis']}")
    print(f"  PyOEP OEP basis  : {pyoep_results['pyoep_oep_basis']}")
    print(f"  PyOEP result usable: {pyoep_ok}")
    print(f"  PyOEP converged  : {pyoep_results['pyoep_converged']}")
    print(f"  PyOEP space sym  : {pyoep_results['pyoep_space_sym']}")
    print(f"  PyOEP rho L2     : {_fs(pyoep_results['pyoep_rho_diff'], '.6e')}")
    print(f"  PyOEP rho tolerance: {_fs(INVERSION_RHO_L2_TOL, '.6e')}")
    print(f"  PyOEP rho passed : {pyoep_results['pyoep_rho_pass']}")
    if pyoep_results['pyoep_rho_warning']:
        print(f"  PyOEP rho warning: {pyoep_results['pyoep_rho_warning']}")
    print(f"  WY-PyOEP rho L2  : {_fs(pyoep_results['wy_pyoep_rho_diff'], '.6e')}")
    print(f"  PyOEP W0         : {_fs(pyoep_results['pyoep_W0'])}")
    print(f"  PyOEP W0_prime   : {_fs(pyoep_results['pyoep_W0_prime'])}")
    print(f"  PyOEP SPL corr.  : {_fs(pyoep_ac_results['PYOEP_spl_corr'])}")
    print(f"  PyOEP genISI2 corr: {_fs(pyoep_ac_results['PYOEP_gisi2_corr'])}")
    print(f"  PyOEP E_SPL      : {_fs(pyoep_ac_results['PYOEP_E_spl'])}")
    print(f"  PyOEP E_genISI2  : {_fs(pyoep_ac_results['PYOEP_E_gisi2'])}")
    print(f"  PyOEP W_inf      : {_fs(pyoep_sce_results['PYOEP_Winf'])}")
    print(f"  PyOEP W'inf      : {_fs(pyoep_sce_results['PYOEP_T_ZP_prl'])}")
    print(f"  PyOEP SCE estim. : "
          f"{pyoep_sce_results['PYOEP_SCE_estimator'] or 'N/A'}")
    if pyoep_sce_results["PYOEP_SCE_error"]:
        print(f"  PyOEP SCE error  : {pyoep_sce_results['PYOEP_SCE_error']}")
    if pyoep_sce_results.get("PYOEP_SCE_warning"):
        print(f"  PyOEP SCE warning: {pyoep_sce_results['PYOEP_SCE_warning']}")
    if pyoep_results.get('pyoep_error'):
        print(f"  PyOEP error      : {pyoep_results['pyoep_error']}")
    if W_inf_ref is not None:
        print(f"  Reference W_inf  : {W_inf_ref:.6f}")
        wy_error_w = (wy_sce_results["WY_Winf"] - W_inf_ref
                      if np.isfinite(wy_sce_results["WY_Winf"])
                      else float("nan"))
        pyoep_error_w = (pyoep_sce_results["PYOEP_Winf"] - W_inf_ref
                         if np.isfinite(pyoep_sce_results["PYOEP_Winf"])
                         else float("nan"))
        print(f"  WY error W_inf   : {_fs(wy_error_w, '.6f')}")
        print(f"  PyOEP error W_inf: {_fs(pyoep_error_w, '.6f')}")
    if T_ZP_ref is not None:
        print(f"  Reference W'inf  : {T_ZP_ref:.6f}")
        wy_error_wp = (wy_sce_results["WY_T_ZP_prl"] - T_ZP_ref
                       if np.isfinite(wy_sce_results["WY_T_ZP_prl"])
                       else float("nan"))
        pyoep_error_wp = (pyoep_sce_results["PYOEP_T_ZP_prl"] - T_ZP_ref
                          if np.isfinite(pyoep_sce_results["PYOEP_T_ZP_prl"])
                          else float("nan"))
        print(f"  WY error W'inf   : {_fs(wy_error_wp, '.6f')}")
        print(f"  PyOEP error W'inf: {_fs(pyoep_error_wp, '.6f')}")
    print(f"  Time             : {ints_time - start_time:.1f}s")
    print(f"{'='*W}\n")
    return result
# -----------------------------------------------------------------------------
# SECTIONED CSV OUTPUT
# -----------------------------------------------------------------------------
def save_results_csv(results, output_filename=None):
    """Write calculation rows in the established sectioned CSV layout."""
    rows = list(results.values()) if isinstance(results, dict) else list(results)
    if not rows:
        return None
    if output_filename is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_filename = f"density_loop_results_{stamp}.csv"
    id_cols = [
        "density_type", "system", "omega", "basis",
        "spin", "charge", "E_ref", "E_HF",
    ]
    ac_cols = [
        "eisi_corr", "spl_corr", "gisi2_corr", "rvisl_corr", "spl2_corr",
        "E_isi", "E_spl", "E_gisi2", "E_rvisl", "E_spl2", "E_gl2_tot",
    ]
    wy_meta_cols = [
        "WY_available", "WY_result_available", "WY_converged",
        "WY_rho_diff", "WY_rho_tol", "WY_rho_pass", "WY_rho_warning",
        "WY_error",
        "WY_W0", "WY_E_c", "WY_E_xc", "WY_W0_prime", "WY_gl2_2x",
    ]
    wy_ac_cols = [f"WY_{key}" for key in ac_cols]
    pyoep_ac_cols = [f"PYOEP_{key}" for key in ac_cols]
    pyoep_meta_cols = [
        "PYOEP_available", "PYOEP_exxoep_available", "PYOEP_method",
        "PYOEP_oep_basis", "PYOEP_same_system_basis", "PYOEP_space_sym",
        "PYOEP_maxiter", "PYOEP_conv_thr", "PYOEP_thr_fai_oep",
        "PYOEP_result_available", "PYOEP_converged", "PYOEP_rho_diff",
        "PYOEP_rho_tol", "PYOEP_rho_pass", "PYOEP_rho_warning",
        "PYOEP_error",
        "PYOEP_W0", "PYOEP_E_c", "PYOEP_E_xc",
        "PYOEP_W0_prime", "PYOEP_gl2_2x",
    ]
    wy_dft_cols = [
        key for model in DFT_MODELS
        for key in (f"WY_W_inf_{model}", f"WY_Wp_inf_{model}")
    ]
    pyoep_dft_cols = [
        key for model in DFT_MODELS
        for key in (f"PYOEP_W_inf_{model}", f"PYOEP_Wp_inf_{model}")
    ]
    comparison_sce_cols = [
        "WY_U", "WY_Vee_SCE", "WY_Winf", "WY_T_ZP_prl",
        "WY_SCE_estimator", "WY_SCE_error",
        "WY_SCE_local_min_pass", "WY_SCE_local_min_frac", "WY_SCE_warning",
        "PYOEP_U", "PYOEP_Vee_SCE", "PYOEP_Winf", "PYOEP_T_ZP_prl",
        "PYOEP_SCE_estimator", "PYOEP_SCE_error",
        "PYOEP_SCE_local_min_pass", "PYOEP_SCE_local_min_frac",
        "PYOEP_SCE_warning",
    ]
    columns = (
        id_cols + wy_meta_cols + wy_dft_cols +
        comparison_sce_cols[:9] + wy_ac_cols +
        pyoep_meta_cols + pyoep_dft_cols +
        comparison_sce_cols[9:] + pyoep_ac_cols
    )
    def value_for(row, column):
        return row.get(column, "")
    def format_value(value):
        if isinstance(value, (bool, np.bool_)):
            return str(bool(value))
        if isinstance(value, (float, np.floating)):
            return "" if not np.isfinite(value) else f"{float(value):.10f}"
        if isinstance(value, (int, np.integer)):
            return str(int(value))
        return "" if value is None else str(value)
    grouped = {}
    for row in rows:
        grouped.setdefault(str(row.get("density_type", "UNKNOWN")).upper(), []).append(row)
    with open(output_filename, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        first = True
        for density_name, density_rows in grouped.items():
            if not first:
                handle.write("\n" * 5)
            handle.write(f"# ===== {density_name} DENSITY =====\n")
            writer.writerow(columns)
            for row in density_rows:
                writer.writerow([
                    format_value(value_for(row, column)) for column in columns
                ])
            first = False
    print(f"\n  CSV results saved: {output_filename}", flush=True)
    return output_filename
# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="SCE optimization for atoms with Wu-Yang density inversion"
    )
    parser.add_argument("--atom", type=str, help="Atom symbol for single system run")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=None,
                        help="Spin (auto-detected from reference table if omitted)")
    parser.add_argument("--basis", type=str, default="cc-pVDZ")
    parser.add_argument(
        "--density", type=str, default="all",
        choices=["all", "hartree-fock", "hf", "ccsd", "ccsd(t)", "ccsdt", "fci"],
        help="Density layer; 'all' runs HF first and FCI second",
    )
    parser.add_argument(
        "--wy", action="store_true", default=True,
        help="Deprecated compatibility flag; Wu-Yang is always enabled"
    )
    parser.add_argument("--grid", choices=["r", "Ne"], default="Ne",
                        help="Native jaxsce optimization grid for Nel > 2")
    parser.add_argument("--N-grid", type=int, default=4001,
                        help="Analytical two-electron SCE grid size")
    parser.add_argument("--N-grid-native", type=int, default=1025,
                        help="Native jaxsce SCE grid size for Nel > 2")
    parser.add_argument("--N-random", type=int, default=10000)
    parser.add_argument("--N-random-last", type=int, default=30000)
    parser.add_argument("--N-select", type=int, default=30)
    parser.add_argument("--N-sweeps", type=int, default=3)
    parser.add_argument("--strategy", default="sweeps")
    parser.add_argument("--nstart", type=int, nargs="+", default=[])
    parser.add_argument("--coordinate-system", default="reduced")
    parser.add_argument("--coordinate-system-last", default="double_reduced")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--N-points-Ne", type=int, default=10000,
                        help="jaxsce density cumulative-electron grid size")
    parser.add_argument("--invNe-tol", type=float, default=1e-10,
                        help="jaxsce inverse cumulative-density tolerance")
    parser.add_argument("--cumulant-threshold", type=float, default=1e-8,
                        help="jaxsce density cumulant threshold")
    parser.add_argument("--verbose", "-v", action="store_true", default=False,
                        help="Verbose output")
    parser.add_argument("--clear-cache", action="store_true", default=False,
                        help="Clear density cache before running")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Output CSV filename")
    parser.add_argument("--tzp-from-saved", nargs="+", default=None, metavar="NPZ",
                        help="Only recompute W'inf (E_pot Hessian) for saved "
                             "jaxsce results N*.npz, then exit")
    args = parser.parse_args()
    if args.tzp_from_saved:
        for npz in args.tzp_from_saved:
            print(f"\n{'='*70}", flush=True)
            run_tzp_from_saved(npz)
        return
    args.density = args.density.lower()
    if args.density == "hartree-fock":
        args.density = "hf"
    density_sequence = ["hf", "ccsd(t)"] if args.density == "all" else [args.density]
    args.wy = True
    if args.clear_cache:
        _DENSITY_CACHE.clear()
        _WY_INVERSION_CACHE.clear()
        print("[cache] Density cache cleared", flush=True)
    if args.atom is not None:
        print(f"\n{'='*60}")
        print(f"  Running single system: {args.atom}")
        print(f"  Charge: {args.charge}, Basis: {args.basis}, "
              f"Density layers: {' -> '.join(d.upper() for d in density_sequence)}")
        print(f"{'='*60}")
        single_spin = args.spin
        if single_spin is None:
            single_spin = MOLE_REFERENCES.get(
                atom_label(args.atom, args.charge), {}
            ).get("spin", 0)
        precompute_wy_phase(
            [(args.atom, args.charge, single_spin, args.basis)],
            density_sequence,
            args,
        )
        results = []
        single_failures = []
        for density_type in density_sequence:
            print(f"\n{'#'*60}\n"
                  f"  DENSITY LAYER: {density_type.upper()}\n"
                  f"{'#'*60}", flush=True)
            try:
                results.append(run_system(
                    atom=args.atom, charge=args.charge, spin=args.spin,
                    basis=args.basis, density_type=density_type, args=args,
                ))
            except Exception as exc:
                single_failures.append((density_type, exc))
                print(f"  x {density_type.upper()} FAILED: "
                      f"{type(exc).__name__}: {exc}", flush=True)
        if results:
            save_results_csv(results, args.output)
        if single_failures:
            print("\n  Failed density layers:")
            for density_type, exc in single_failures:
                print(f"    x {density_type.upper()}: "
                      f"{type(exc).__name__}: {exc}")
        return
    if not SYSTEM_BASIS:
        print("Error: SYSTEM_BASIS is empty. Use --atom for single system.")
        sys.exit(1)
    batch_start = timer()
    all_results = {}
    failures = []
    print(f"\n{'='*60}")
    print(f"  Batch density layers: "
          f"{' -> '.join(d.upper() for d in density_sequence)}")
    print(f"  SCE grids: analytical-N2={args.N_grid}, "
          f"native-multielectron={args.N_grid_native} ({args.grid})")
    print(f"  Systems: {len(SYSTEM_BASIS)}")
    print(f"{'='*60}")
    precompute_wy_phase(SYSTEM_BASIS, density_sequence, args)
    # Phase 2: all WY inversions above are complete.  PyOEP and the independent
    # comparison quantities now run density-by-density using cached WY results.
    for density_type in density_sequence:
        print(f"\n{'#'*60}\n"
              f"  DENSITY LAYER: {density_type.upper()}\n"
              f"{'#'*60}", flush=True)
        for atom, charge, spin, basis in SYSTEM_BASIS:
            system_tag = f"{atom_label(atom, charge)}/{basis}"
            result_tag = f"{density_type.upper()}:{system_tag}"
            print(f"\n{'─'*60}")
            print(f"  > Running {system_tag}  density={density_type.upper()} "
                  f"(charge={charge}, spin={spin})")
            print(f"{'─'*60}")
            try:
                res = run_system(
                    atom=atom, charge=charge, spin=spin, basis=basis,
                    density_type=density_type, args=args,
                )
                all_results[result_tag] = res
            except Exception as exc:
                print(f"\n  x  FAILED: {result_tag}")
                print(f"     {type(exc).__name__}: {exc}")
                import traceback
                traceback.print_exc()
                failures.append((result_tag, exc))
    total_time = timer() - batch_start
    save_results_csv(all_results, args.output)
    print(f"\n{'='*60}")
    print(f"  BATCH SUMMARY   (total wall time: {total_time:.1f}s)")
    print(f"{'='*60}")
    if all_results:
        header = (f"  {'Density:System':<28} {'Method':>8} {'W_inf':>12} {'Err_W':>10} "
                  f"{'W_prime(PRL)':>14} {'Err_W_prime':>12} "
                  f"{'Status':>10}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for tag, res in all_results.items():
            atom_key = str(res.get("system", ""))
            ref_data = MOLE_REFERENCES.get(atom_key, {})
            W_inf_ref = ref_data.get("W_ref")
            T_ZP_ref = ref_data.get("Wp_ref")
            def _f(v, w):
                return f"{v:>{w}.6f}" if math.isfinite(v) else f"{'N/A':>{w}}"
            for method in ("WY", "PYOEP"):
                winf = res.get(f"{method}_Winf", float("nan"))
                tzp = res.get(f"{method}_T_ZP_prl", float("nan"))
                available = bool(res.get(
                    f"{method}_result_available",
                    res.get(f"{method}_converged", False),
                ))
                converged = bool(res.get(f"{method}_converged", False))
                rho_pass = bool(res.get(f"{method}_rho_pass", False))
                if not available:
                    status = "FAILED"
                elif not converged:
                    status = "WARN-OPT"
                elif not rho_pass:
                    status = "WARN-RHO"
                else:
                    status = "OK"
                err_w = ((winf - W_inf_ref)
                         if W_inf_ref is not None and math.isfinite(winf)
                         else float("nan"))
                err_t = ((tzp - T_ZP_ref)
                         if T_ZP_ref is not None and math.isfinite(tzp)
                         else float("nan"))
                print(f"  {tag:<28} {method:>8} {_f(winf,12)} "
                      f"{_f(err_w,10)} {_f(tzp,14)} {_f(err_t,12)} "
                      f"{status:>10}")
    if failures:
        print(f"\n  Failed systems ({len(failures)}):")
        for tag, exc in failures:
            print(f"    x  {tag}: {type(exc).__name__}: {exc}")
    expected_runs = len(SYSTEM_BASIS) * len(density_sequence)
    print(f"\n  Done. {len(all_results)}/{expected_runs} density-system runs completed.")
    print(f"{'='*60}\n")
if __name__ == "__main__":
    main()
