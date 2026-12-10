"""
Cache of the Pyomo (SAIMPS) reference on the fixed test problems.

The reference of a test problem depends only on its expected costs, its saved
noise draw, the noise factor, the margin and the solver code, never on the
agent: recomputing it at every evaluation (~8 minutes per evaluation of a
multi-cluster run) is wasted time. Each cached solution is stored under a
fingerprint of exactly those inputs, so an entry whose problem, noise, margin
or solver source changed is never used: the reference is then recomputed.

Build the cache with ``python analysis/precompute_pyomo_cache.py``.
"""
import glob
import hashlib
import os
import pickle

_SOLVER_DIGESTS = {}
_CACHES = {}


def _solver_digest(solver_module) -> bytes:
    """Hash of every source file of the solver package (model + solver)."""
    directory = os.path.dirname(os.path.abspath(solver_module.__file__))
    if directory not in _SOLVER_DIGESTS:
        digest = hashlib.sha256()
        for path in sorted(glob.glob(os.path.join(directory, "*.py"))):
            if os.path.basename(path) == os.path.basename(__file__):
                continue
            digest.update(os.path.basename(path).encode())
            with open(path, "rb") as f:
                digest.update(f.read())
        _SOLVER_DIGESTS[directory] = digest.digest()
    return _SOLVER_DIGESTS[directory]


def fingerprint(problem: dict, noise_factor: float, margin: float,
                solver_module) -> str:
    digest = hashlib.sha256(_solver_digest(solver_module))
    digest.update(pickle.dumps(
        (problem["problem_data"], problem["noise_u"],
         float(noise_factor), float(margin)),
        protocol=4,
    ))
    return digest.hexdigest()


def load(path: str) -> dict:
    """{fingerprint: solution}; empty if the file does not exist."""
    if path not in _CACHES:
        solutions = {}
        if os.path.exists(path):
            with open(path, "rb") as f:
                solutions = pickle.load(f)["solutions"]
        _CACHES[path] = solutions
    return _CACHES[path]


def lookup(path: str, problem: dict, noise_factor: float, margin: float,
           solver_module):
    """Cached solution of `problem`, or None if it is not (validly) cached."""
    return load(path).get(
        fingerprint(problem, noise_factor, margin, solver_module)
    )
