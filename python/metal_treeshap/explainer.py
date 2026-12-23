# SPDX-License-Identifier: Apache-2.0
"""Public compiled-model API for MetalTreeShap."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from importlib import resources
from mmap import PAGESIZE as _PAGE_BYTES
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np

_native_import_error: ImportError | None = None
try:
    from . import _native
except ImportError as error:  # Source-tree docs/imports remain usable.
    _native = None
    # Exception targets are cleared when an ``except`` suite exits. Keep a separate
    # reference so the delayed, user-facing error can retain the original cause.
    _native_import_error = error


def _require_native():
    if _native is None:
        raise RuntimeError(
            "MetalTreeShap's native extension is unavailable. Install the package from "
            "a wheel or build it on Apple Silicon with nanobind and the pinned metal-cpp "
            "headers."
        ) from _native_import_error
    return _native


_COMPLEX_INPUT_ERROR = (
    "complex input is not supported; take the real part explicitly if that is intended"
)
_F32_DTYPE = np.dtype(np.float32)


def _is_complex_dtype(dtype: Any) -> bool:
    try:
        return bool(np.issubdtype(np.dtype(dtype), np.complexfloating))
    except (TypeError, ValueError):
        # Some third-party extension dtypes cannot be represented by np.dtype.
        return False


def _contains_nested_complex(value: Any, seen: set[int]) -> bool:
    """Inspect containers stored inside object arrays without following cycles."""
    if isinstance(value, (complex, np.complexfloating)):
        return True
    if _is_complex_dtype(getattr(value, "dtype", None)):
        return True
    try:
        if np.iscomplexobj(value):
            return True
    except (TypeError, ValueError):
        pass

    if isinstance(value, np.ndarray):
        if value.dtype != np.dtype(object) or id(value) in seen:
            return False
        seen.add(id(value))
        return any(_contains_nested_complex(item, seen) for item in value.flat)
    if isinstance(value, (list, tuple)):
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(_contains_nested_complex(item, seen) for item in value)
    if isinstance(value, Mapping):
        if id(value) in seen:
            return False
        seen.add(id(value))
        return any(_contains_nested_complex(item, seen) for item in value.values())
    return False


def _reject_declared_complex(value: Any) -> None:
    """Reject complex dtype metadata without materializing an array-like."""
    dtype = getattr(value, "dtype", None)
    if dtype is not None and _is_complex_dtype(dtype):
        raise TypeError(_COMPLEX_INPUT_ERROR)

    # DataFrame-like objects expose one dtype per column rather than a scalar dtype.
    dtypes = getattr(value, "dtypes", None)
    if dtypes is not None:
        try:
            declared_dtypes = list(dtypes)
        except TypeError:
            declared_dtypes = []
        for column_dtype in declared_dtypes:
            if _is_complex_dtype(column_dtype):
                raise TypeError(_COMPLEX_INPUT_ERROR)


def _reject_complex_array(array: np.ndarray) -> None:
    """Reject complex values in one already-materialized array."""
    if _is_complex_dtype(array.dtype):
        raise TypeError(_COMPLEX_INPUT_ERROR)
    if array.dtype == np.dtype(object):
        # Object arrays can contain complex scalars without advertising a complex
        # dtype, including nested zero-dimensional arrays.  They require element
        # inspection, but only inputs that already need numeric conversion take this
        # path.
        if _contains_nested_complex(array, set()):
            raise TypeError(_COMPLEX_INPUT_ERROR)


def _checked_array(value: Any) -> np.ndarray:
    """Materialize an array-like once and reject complex data in that exact result."""
    _reject_declared_complex(value)
    array = np.asanyarray(value)
    _reject_complex_array(array)
    return array


def _declares_object_dtype(value: Any) -> bool:
    """Whether any declared dtype could hide arbitrary Python objects.

    Inputs that declare only non-object dtypes — including extension dtypes numpy
    cannot represent, such as pandas ``Float32`` — cannot smuggle complex scalars
    past ``_reject_declared_complex``, so they keep the fast single-conversion path.
    An object dtype, or an input declaring no dtypes at all, requires element
    inspection of a lossless materialization instead (which costs seconds on large
    frames and must stay off the common typed path).
    """
    declared: list[Any] = []
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        declared.append(dtype)
    dtypes = getattr(value, "dtypes", None)
    if dtypes is not None:
        try:
            declared.extend(list(dtypes))
        except TypeError:
            return True  # unenumerable dtype metadata: fall back to inspection
    if not declared:
        return True
    for column_dtype in declared:
        try:
            if np.dtype(column_dtype) == np.dtype(object):
                return True
        except (TypeError, ValueError):
            continue  # extension dtype numpy cannot represent: typed, not object
    return False


def _value(element: Any, name: str) -> Any:
    if isinstance(element, Mapping):
        return element[name]
    dtype = getattr(element, "dtype", None)
    if dtype is not None and getattr(dtype, "names", None) and name in dtype.names:
        return element[name]
    return getattr(element, name)


def _condition_value(element: Any, flat_name: str, nested_name: str) -> Any:
    try:
        return _value(element, flat_name)
    except (AttributeError, KeyError, ValueError):
        condition = _value(element, "split_condition")
        return _value(condition, nested_name)


def _pack_paths(paths: Iterable[Any]) -> tuple[np.ndarray, ...]:
    elements = paths if isinstance(paths, list) else list(paths)
    try:
        # Fast path: flat attribute access, one comprehension per column. This covers the
        # packaged extractor's PathElement (the from_xgboost hot path, where the generic
        # per-element/per-field dispatch below measurably dominated model load time) and
        # anything else exposing the same flat attributes. Reads are side-effect free, so
        # an element of any other shape simply falls through to the generic packing.
        columns: tuple[list[Any], ...] = (
            [e.path_idx for e in elements],
            [e.feature_idx for e in elements],
            [e.group for e in elements],
            [e.lower for e in elements],
            [e.upper for e in elements],
            [e.is_missing_branch for e in elements],
            [e.zero_fraction for e in elements],
            [e.v for e in elements],
        )
    except AttributeError:
        columns = tuple([] for _ in range(8))
        for element in elements:
            columns[0].append(_value(element, "path_idx"))
            columns[1].append(_value(element, "feature_idx"))
            columns[2].append(_value(element, "group"))
            columns[3].append(
                _condition_value(element, "lower", "feature_lower_bound")
            )
            columns[4].append(
                _condition_value(element, "upper", "feature_upper_bound")
            )
            columns[5].append(
                _condition_value(element, "is_missing_branch", "is_missing_branch")
            )
            columns[6].append(_value(element, "zero_fraction"))
            columns[7].append(_value(element, "v"))
    dtypes = (np.uint64, np.int64, np.int32, np.float32, np.float32, np.uint8,
              np.float64, np.float32)
    return tuple(np.ascontiguousarray(values, dtype=dtype)
                 for values, dtype in zip(columns, dtypes, strict=True))


def _resolve_kernel(kernel: str | PathLike[str] | None) -> tuple[str, bool]:
    if kernel is None:
        resource = resources.files("metal_treeshap").joinpath("treeshap.metal")
        if resource.is_file():
            return resource.read_text(encoding="utf-8"), False
        source_checkout = Path(__file__).resolve().parents[2] / "shaders" / "treeshap.metal"
        if source_checkout.is_file():
            return source_checkout.read_text(encoding="utf-8"), False
        raise FileNotFoundError("packaged treeshap.metal shader is missing")
    path = Path(kernel).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".metallib":
        return str(path), True
    return path.read_text(encoding="utf-8"), False


class MetalTreeExplainer:
    """A compiled TreeSHAP model backed by a reusable Metal pipeline and buffers.

    Construct with :meth:`from_paths` or :meth:`from_xgboost`. Single-output calls return
    ``(rows, features + 1)``; multi-output calls return
    ``(rows, groups, features + 1)``. The final column is the bias/intercept term.
    """

    def __init__(self, native: Any, *, num_groups: int, num_features: int) -> None:
        self._native = native
        self.num_groups = int(num_groups)
        self.num_features = int(num_features)

    @classmethod
    def from_paths(
        cls,
        paths: Iterable[Any],
        *,
        num_groups: int,
        num_features: int,
        intercepts: Iterable[float],
        kernel: str | PathLike[str] | None = None,
        rows_per_simdgroup: int | None = None,
        threads_per_threadgroup: int = 256,
        accumulation: str = "atomic",
        model_storage: str = "shared",
        algorithm: str = "quadrature",
        deterministic_scratch_mib: int = 256,
        atomic_tile_rows: int = 0,
        tree_kernel: str = "auto",
    ) -> "MetalTreeExplainer":
        """Compile pre-extracted root-to-leaf paths once for repeated explanations.

        The default ``algorithm="quadrature"`` uses adaptive quadrature.
        Set ``algorithm="treeshap"`` for the original path weights.

        For atomic quadrature, ``tree_kernel="auto"`` selects a kernel. Set
        ``"fused"`` or ``"compact"`` to prefer one implementation. Unsupported
        models can fall back to pathwise evaluation. Other modes ignore the
        preference. See ``last_timings["tree_kernel"]`` for the actual dispatch.

        Omit ``rows_per_simdgroup`` to select the row count from the model shape.
        It and ``threads_per_threadgroup`` have no effect on atomic quadrature of
        tree models, which uses its own layout.
        """
        if int(num_groups) <= 0 or int(num_features) <= 0:
            raise ValueError("num_groups and num_features must be positive")
        packed = _pack_paths(paths)
        intercept_array = np.ascontiguousarray(
            list(intercepts),
            dtype=np.float64,
        )
        if intercept_array.shape != (int(num_groups),):
            raise ValueError("intercepts must contain one value per output group")
        kernel_spec, is_metallib = _resolve_kernel(kernel)
        native_module = _require_native()
        native = native_module.NativeExplainer(
            *packed,
            int(num_groups),
            int(num_features),
            intercept_array,
            kernel_spec,
            is_metallib,
            model_storage,
            algorithm,
            accumulation,
            tree_kernel,
        )
        native.configure(
            rows_per_simdgroup=None if rows_per_simdgroup is None else int(rows_per_simdgroup),
            threads_per_threadgroup=int(threads_per_threadgroup),
            accumulation=accumulation,
            deterministic_scratch_mib=int(deterministic_scratch_mib),
            atomic_tile_rows=int(atomic_tile_rows),
        )
        return cls(native, num_groups=num_groups, num_features=num_features)

    @classmethod
    def from_xgboost(
        cls,
        model: Any,
        **kwargs: Any,
    ) -> "MetalTreeExplainer":
        """Extract and compile an XGBoost Booster, JSON model path, or model dictionary.

        Loading a saved JSON model does not require XGBoost to be installed. Passing a
        live Booster requires XGBoost only because that object owns the model.
        The keyword options match :meth:`from_paths`, including ``algorithm``
        and the atomic quadrature preference ``tree_kernel``.
        """
        try:
            from ._extract_paths import extract_model
        except ModuleNotFoundError as error:
            if error.name != f"{__package__}._extract_paths":
                raise
            # Development-source fallback; wheels install the same checked-in extractor
            # as ``metal_treeshap._extract_paths`` via CMake.
            try:
                from tools.extract_paths import extract_model
            except ModuleNotFoundError as tools_error:
                raise RuntimeError(
                    "metal-treeshap is running from a source tree without the packaged "
                    "extractor; run from the repository root so tools/extract_paths.py "
                    "is importable, or install the built wheel"
                ) from tools_error
        if hasattr(model, "get_booster"):
            model = model.get_booster()
        if isinstance(model, PathLike):
            model = str(model)
        extracted = extract_model(model)
        return cls.from_paths(
            extracted.paths,
            num_groups=extracted.num_groups,
            num_features=extracted.num_features,
            intercepts=extracted.intercepts,
            **kwargs,
        )

    def explain(self, X: Any, *, keep_group_axis: bool = False) -> np.ndarray:
        """Return additive feature contributions for a 2-D dense input matrix."""
        # Fast path for the common case: a native C-contiguous float32 ndarray (exact
        # type check excludes MaskedArray, subclasses, DataFrames, and object arrays).
        if (
            type(X) is np.ndarray
            and X.dtype == _F32_DTYPE
            and X.flags.c_contiguous
            and X.flags.aligned
        ):
            if X.ndim != 2:
                raise ValueError("X must be a 2-D array")
            if X.shape[1] != self.num_features:
                raise ValueError(
                    f"X has {X.shape[1]} features; model expects {self.num_features}"
                )
            output = self._native.explain(X, 0)
            if self.num_groups == 1 and not keep_group_axis:
                return output[:, 0, :]
            return output
        # Check the original object first: an adapter may advertise a complex dtype
        # while returning an already-truncated real array from to_numpy().
        to_numpy = getattr(X, "to_numpy", None)
        if callable(to_numpy):
            # Declared dtypes are checked first and are decisive for typed columns: an
            # honest adapter cannot hide complex values behind a non-complex,
            # non-object dtype, so fully-typed inputs keep the single coerced
            # conversion below (the lossless element-scanning path cost seconds per
            # call on large nullable frames when applied unconditionally).
            _reject_declared_complex(X)
            if _declares_object_dtype(X):
                # Object columns (or inputs declaring no dtypes at all) can hide
                # complex scalars behind a real-looking coercion: inspect a lossless
                # materialization before any lossy conversion.
                matrix = _checked_array(to_numpy())
                if matrix.dtype == np.dtype(object):
                    try:
                        converted = to_numpy(dtype=np.float32, na_value=np.nan)
                    except TypeError:
                        pass
                    else:
                        matrix = _checked_array(converted)
            else:
                # pandas nullable dtypes expose missing values as ``pd.NA`` when
                # coerced via plain np.asarray.  Request the dense float
                # representation explicitly while keeping pandas an optional
                # dependency; the cheap result check still catches an adapter whose
                # coerced output is complex despite its declared dtypes.
                try:
                    converted = to_numpy(dtype=np.float32, na_value=np.nan)
                except TypeError:
                    # polars/xarray expose to_numpy() without dtype/na_value keywords.
                    converted = to_numpy()
                matrix = _checked_array(converted)
        else:
            matrix = _checked_array(X)
        if isinstance(matrix, np.ma.MaskedArray):
            # np.asarray would silently drop the mask and expose the backing storage;
            # a masked entry means "missing", which is NaN in the XGBoost contract.
            matrix = matrix.astype(np.float32).filled(np.nan)
        matrix = np.asarray(matrix)
        if matrix.ndim != 2:
            raise ValueError("X must be a 2-D array")
        if matrix.shape[1] != self.num_features:
            raise ValueError(
                f"X has {matrix.shape[1]} features; model expects {self.num_features}"
            )
        capacity = 0
        if matrix.dtype == _F32_DTYPE and matrix.flags.c_contiguous and matrix.flags.aligned:
            converted = matrix
        else:
            # A conversion copy is needed anyway; make it page-padded so the native
            # host can wrap it zero-copy (bytesNoCopy requires a page-multiple length,
            # which rows*cols*4 essentially never is on its own).
            rows, cols = matrix.shape
            count = rows * cols
            padded_count = -(-(count * 4) // _PAGE_BYTES) * _PAGE_BYTES // 4
            backing = np.empty(padded_count, dtype=np.float32)
            converted = backing[:count].reshape(rows, cols)
            np.copyto(converted, matrix, casting="unsafe")
            capacity = backing.nbytes
        output = self._native.explain(converted, x_capacity_bytes=capacity)
        if self.num_groups == 1 and not keep_group_axis:
            return output[:, 0, :]
        return output

    def shap_values(self, X: Any, *, keep_group_axis: bool = False) -> np.ndarray:
        """Return SHAP values using the familiar ``TreeExplainer`` method name.

        This is the same operation and has the same shape contract as :meth:`explain`;
        it is provided as a compatibility convenience for code that already calls
        ``shap_values`` on tree explainers.
        """
        return self.explain(X, keep_group_axis=keep_group_axis)

    __call__ = explain

    @property
    def num_bins(self) -> int:
        return int(self._native.num_bins)

    @property
    def quadrature_points(self) -> int:
        """Model-wide pathwise order bound, or zero for classic or bias-only models."""
        return int(self._native.quadrature_points)

    @property
    def storage_mode(self) -> str:
        return str(self._native.storage_mode)

    @property
    def last_timings(self) -> dict | None:
        """Timing and dispatch metadata from the most recent explain call.

        Returns ``None`` before the first call. The ``tree_kernel`` entry reports
        ``"fused"``, ``"compact"``, ``"pathwise"``, or ``"none"`` when no kernel ran.
        Other entries include ``gpu_s``, ``total_s``, ``x_zero_copy`` and tile counts.
        """
        return self._native.last_timings

    def trim_buffers(self) -> None:
        """Release persistent native buffers retained across calls.

        This also frees idle output buffers. Arrays still in use remain valid.
        """
        self._native.trim_buffers()
