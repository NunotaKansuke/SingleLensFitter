from __future__ import annotations

import sys
import os
from pathlib import Path

import numpy as np
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext as _build_ext


FIT_CPP_SOURCE = Path("src/singopt/_vbm_cpp.cpp")
PARALLAX_CPP_SOURCE = Path("src/singopt/_parallax_cpp.cpp")


def _compile_and_link_args() -> tuple[list[str], list[str]]:
    """Return platform-specific flags for the mandatory C++ backend."""
    if sys.platform == "win32":
        return ["/O2", "/std:c++17", "/openmp"], []
    if sys.platform == "darwin":
        # Apple does not ship an OpenMP runtime.  macOS wheels disable the
        # OpenMP pragmas so they do not depend on the Homebrew libomp version
        # or on a particular macOS deployment target.  Local source builds
        # keep OpenMP enabled unless this switch is set explicitly.
        if os.environ.get("SINGOPT_DISABLE_OPENMP", "").lower() in {"1", "true", "yes"}:
            return ["-O3", "-fno-math-errno", "-std=c++17"], []
        return ["-O3", "-fno-math-errno", "-std=c++17", "-Xpreprocessor", "-fopenmp"], ["-lomp"]
    return ["-O3", "-fno-math-errno", "-std=c++17", "-fopenmp"], ["-fopenmp"]


class build_ext(_build_ext):
    """Build the C++ backend as a required extension.

    The default workflow uses the compiled anomaly grid and the canonical
    SciPy-based fitter API, so the package should fail during install if the
    compiled backend cannot be built instead of installing a package that
    later fails at runtime.
    """

    def build_extensions(self) -> None:
        compile_args, link_args = _compile_and_link_args()
        for ext in self.extensions:
            ext.include_dirs.append("vendor")
            if ext.name == "singopt._vbm_cpp" and os.environ.get("SINGOPT_XLA_INCLUDE"):
                ext.include_dirs.append(os.environ["SINGOPT_XLA_INCLUDE"])
                ext.define_macros.append(("SINGOPT_XLA_FFI", "1"))
            ext.extra_compile_args = list(ext.extra_compile_args or []) + compile_args
            ext.extra_link_args = list(ext.extra_link_args or []) + link_args

        try:
            super().build_extensions()
        except Exception as exc:
            raise RuntimeError(
                "Failed to build the singopt C++ extensions. "
                "Make sure a C++17 compiler and OpenMP runtime are available."
            ) from exc


magnification_headers = [
    "src/singopt/cpp/magnification.hpp",
    "vendor/lcbinint/single.hpp",
    "vendor/lcbinint/single_series.hpp",
    "vendor/lcbinint/single_photometry.inc",
]
extensions = []

extensions.append(
    Extension(
        "singopt._vbm_cpp",
        [str(FIT_CPP_SOURCE), "vendor/lcbinint/single.cpp"],
        include_dirs=[np.get_include(), str(FIT_CPP_SOURCE.parent)],
        language="c++",
        depends=[str(FIT_CPP_SOURCE), *magnification_headers],
    )
)
extensions.append(
    Extension(
        "singopt._parallax_cpp",
        [str(PARALLAX_CPP_SOURCE), "vendor/lcbinint/single.cpp"],
        include_dirs=[np.get_include(), str(PARALLAX_CPP_SOURCE.parent)],
        language="c++",
        depends=[
            str(PARALLAX_CPP_SOURCE),
            "src/singopt/cpp/ephemeris.hpp",
            "src/singopt/cpp/sky_projection.hpp",
            "src/singopt/cpp/parallax_trajectory.hpp",
            *magnification_headers,
        ],
    )
)

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": build_ext},
)
