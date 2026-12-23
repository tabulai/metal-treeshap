#!/usr/bin/env python3
"""Installed-wheel checks for the Metal quadrature backend."""

from __future__ import annotations

import os
import unittest
from itertools import product
from math import comb, inf
from pathlib import Path

import numpy as np

if __name__ != "__main__" and os.environ.get("METAL_TREESHAP_TEST_INSTALLED") != "1":
    import pytest

    pytest.skip(
        "Rebuild the wheel and set METAL_TREESHAP_TEST_INSTALLED=1",
        allow_module_level=True,
    )

from metal_treeshap import MetalTreeExplainer

ROOT = Path(
    os.environ.get("METAL_TREESHAP_SOURCE_DIR", Path(__file__).resolve().parents[1])
)


def _records(paths):
    for pid, (group, value, edges) in enumerate(paths):
        for f, z, lo, hi, missing in [(-1, 1.0, -inf, inf, True), *edges]:
            yield dict(
                path_idx=pid,
                feature_idx=f,
                group=group,
                v=value,
                zero_fraction=z,
                lower=lo,
                upper=hi,
                is_missing_branch=missing,
            )


def _exhaustive_shap(paths, intercepts, X):
    """Evaluate all coalitions directly on the unmerged edges of a small model."""
    rows, n = X.shape
    scores = np.tile(intercepts, (1 << n, rows, 1))
    for group, value, edges in paths:
        splits = []
        for f, z, lo, hi, missing in edges:
            x = X[:, f]
            # +inf follows an interval with an unbounded upper end.
            hit = (lo <= x) & ((x < hi) | (hi == inf))
            splits.append((1 << f, z, np.where(np.isnan(x), missing, hit)))
        for mask in range(1 << n):
            contribution = np.full(rows, value, dtype=np.float64)
            for bit, z, hit in splits:
                contribution *= hit if mask & bit else z
            scores[mask, :, group] += contribution
    out = np.zeros((rows, len(intercepts), n + 1))
    out[:, :, -1] = scores[0]
    for f in range(n):
        for mask in range(1 << n):
            if not mask & (1 << f):
                delta = scores[mask | (1 << f)] - scores[mask]
                out[:, :, f] += delta / (n * comb(n - 1, mask.bit_count()))
    return out


class QuadratureTests(unittest.TestCase):
    def test_order_boundaries_and_deep_symmetric_path(self):
        # All features play the same role when every split passes. At depth 31
        # a fixed 8-point rule misses the exact share by 1.16e-5 per feature.
        z = 1 / 16
        for depth, points in [
            (1, 1),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 4),
            (8, 4),
            (9, 8),
            (13, 8),
            (14, 8),
            (16, 8),
            (17, 16),
            (31, 16),
        ]:
            for kernel in ("auto", "compact"):
                with self.subTest(depth=depth, kernel=kernel):
                    edges = [(f, z, 0, inf, False) for f in range(depth)]
                    model = MetalTreeExplainer.from_paths(
                        _records([(0, 1.0, edges)]),
                        num_features=depth,
                        num_groups=1,
                        intercepts=[0],
                        algorithm="quadrature",
                        tree_kernel=kernel,
                    )
                    self.assertEqual(model.quadrature_points, points)
                    X = np.zeros((9, depth), dtype=np.float32)
                    for rows in (1, len(X)):
                        values = model(X[:rows])
                        np.testing.assert_allclose(
                            values[:, :-1], (1 - z**depth) / depth, atol=1e-6
                        )
                        np.testing.assert_allclose(values[:, -1], z**depth, atol=1e-7)

    def test_mixed_paths_against_all_coalitions(self):
        # Repeated splits on feature 0 give four distinct features on the
        # longest path. On the second path only NaN satisfies both splits.
        paths = [
            (
                0,
                2.0,
                [
                    (0, 0.5, 0, inf, True),
                    (1, 0.0, 0, inf, False),
                    (2, 0.25, -inf, 2, True),
                    (0, 0.5, -inf, 1, False),
                    (3, 1.0, -inf, 0, False),
                ],
            ),
            (0, -1.5, [(0, 0.5, -inf, 1, True), (0, 0.5, 1, inf, True)]),
            (1, -3.0, [(0, 0.75, -inf, 1, False), (1, 0.25, 0, inf, True)]),
            (1, 0.5, []),
        ]
        intercepts = [0.25, -0.75]
        X = np.array(
            [
                [0, 1, 1, -1],
                [0, -1, 1, -1],
                [1, 0, 2, 0],
                [np.nan, 1, 1, -1],
                [0, np.nan, np.nan, 0],
            ],
            dtype=np.float32,
        )
        expected = _exhaustive_shap(paths, intercepts, X)
        for mode in ("atomic", "simdgroup", "deterministic"):
            for storage in ("shared", "private"):
                with self.subTest(mode=mode, storage=storage):
                    model = MetalTreeExplainer.from_paths(
                        _records(paths),
                        num_features=4,
                        num_groups=2,
                        intercepts=intercepts,
                        algorithm="quadrature",
                        accumulation=mode,
                        model_storage=storage,
                        rows_per_simdgroup=2,
                        atomic_tile_rows=3,
                    )
                    self.assertEqual(model.quadrature_points, 2)
                    actual = model(X)
                    np.testing.assert_allclose(actual, expected, atol=2e-6)
                    if mode == "deterministic":
                        np.testing.assert_array_equal(actual, model(X))

    def test_independent_products_in_one_simd_group(self):
        # A path starts at every possible reduction interval for the 4- and
        # 8-point rules. The last case places a 16-point path at lane 14.
        for depths, points in (
            ((1, 5, 5, 5, 5, 5), 4),
            ((1, 9, 9, 9), 8),
            ((3, 9, 17), 16),
        ):
            groups, columns = len(depths), max(depths)
            paths = []
            X = np.zeros((2, columns), dtype=np.float32)
            X[1, :] = -1
            expected = np.zeros((2, groups, columns + 1))
            for i, depth in enumerate(depths):
                z = (i + 1) / 8
                paths.append((i, 1.0, [(f, z, 0, inf, False) for f in range(depth)]))
                expected[:, i, -1] = z**depth
                expected[0, i, :depth] = (1 - z**depth) / depth
                expected[1, i, :depth] = -(z**depth) / depth
            options = dict(
                num_groups=groups,
                num_features=columns,
                intercepts=[0.0] * groups,
                accumulation="deterministic",
            )
            model = MetalTreeExplainer.from_paths(_records(paths), **options)
            explicit = MetalTreeExplainer.from_paths(
                _records(paths), algorithm="quadrature", **options
            )
            self.assertEqual(model.num_bins, 1)
            self.assertEqual(model.quadrature_points, points)
            actual = model(X)
            np.testing.assert_array_equal(actual, explicit(X))
            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_atomic_all_masks(self):
        # The repeated split leaves 10 distinct features, so the rows cover every
        # outcome of the first path. No two paths share a prefix.
        paths = []
        for i, depth in enumerate((10, 9, 7, 5, 4, 2)):
            lo, hi = (-inf, 0) if i % 2 else (0, inf)
            edges = [
                ((j + i) % 10, (j + 1) / (depth + 1), lo, hi, j % 2 == 0)
                for j in range(depth)
            ]
            if i == 0:
                edges.append((2, 0.75, -inf, 1, False))
            paths.append((i % 2, (-1.0) ** i / (i + 1), edges))
        masks = np.arange(1024)[:, None] & (1 << np.arange(10))
        special = np.full((3, 10), [[np.nan], [-inf], [inf]])
        X = np.vstack((np.where(masks, 0, -1), special)).astype(np.float32)
        intercepts = [0.25, -0.5]
        expected = _exhaustive_shap(paths, intercepts, X)
        for storage, tile in (("shared", 0), ("private", 257)):
            with self.subTest(storage=storage):
                model = MetalTreeExplainer.from_paths(
                    _records(paths),
                    num_features=10,
                    num_groups=2,
                    intercepts=intercepts,
                    tree_kernel="compact",
                    model_storage=storage,
                    atomic_tile_rows=tile,
                )
                for n in (31, 32, 33, len(X)):
                    np.testing.assert_allclose(model(X[:n]), expected[:n], atol=2e-6)
                    # The repeated split makes fusion costlier than the merged paths.
                    self.assertEqual(model.last_timings["tree_kernel"], "pathwise")

    def test_forced_tree_kernels_at_lane_and_tile_boundaries(self):
        # Two leaves share a repeated split. The second group uses one split.
        prefix = [
            (0, 0.75, 0, inf, False),
            (1, 0.5, -inf, 0, True),
            (0, 0.5, -inf, 1, True),
        ]
        paths = [
            (0, 1.5, prefix + [(2, 0.25, -inf, 0, True)]),
            (0, -0.5, prefix + [(2, 0.75, 0, inf, False)]),
            (1, 2.0, [(1, 0.25, -inf, 1, False)]),
        ]
        X = np.array(
            list(product([-inf, -1, -0.0, 1, inf, np.nan], repeat=3)), dtype=np.float32
        )
        intercepts = [0.25, -0.75]
        expected = _exhaustive_shap(paths, intercepts, X)
        for kernel, storage in (("fused", "shared"), ("compact", "private")):
            model = MetalTreeExplainer.from_paths(
                _records(paths),
                num_features=3,
                num_groups=2,
                intercepts=intercepts,
                tree_kernel=kernel,
                model_storage=storage,
                atomic_tile_rows=65,
            )
            for n in (1, 31, 32, 33, 63, 64, 65, 66, 131, len(X)):
                with self.subTest(kernel=kernel, rows=n):
                    np.testing.assert_allclose(model(X[:n]), expected[:n], atol=2e-6)
                    self.assertEqual(model.last_timings["tree_kernel"], kernel)
                    self.assertEqual(model.last_timings["atomic_tiles"], (n + 64) // 65)

    def test_auto_switch_and_output_lifetime(self):
        fixture = ROOT / "tests" / "fixtures" / "binary-depth6"
        X = np.loadtxt(fixture / "X.csv", delimiter=",", dtype=np.float32)
        expected = np.loadtxt(fixture / "expected_contribs.csv", delimiter=",")
        model = MetalTreeExplainer.from_xgboost(fixture / "model.json")
        # A view into a byte stream may be contiguous but unaligned. Both
        # kernels can prepare small inputs with native float loads.
        misaligned = np.ndarray(
            (1, X.shape[1]), np.float32, buffer=bytearray(X[0].nbytes + 1), offset=1
        )
        misaligned[0] = X[0]
        self.assertFalse(misaligned.flags.aligned)
        first = model(misaligned)
        self.assertEqual(model.last_timings["tree_kernel"], "fused")
        indices = np.arange(8192) % len(X)
        large = model(X[indices])
        self.assertEqual(model.last_timings["tree_kernel"], "compact")
        last = model(X[1:2])
        self.assertEqual(model.last_timings["tree_kernel"], "fused")

        # Single-group outputs are views. Keep all three live across trimming,
        # another large call with different rows and destruction of the explainer.
        self.assertEqual(model(X[:0]).shape, (0, X.shape[1] + 1))
        self.assertEqual(model.last_timings["tree_kernel"], "none")
        model.trim_buffers()
        np.testing.assert_allclose(
            model(X[indices[::-1]]), expected[indices[::-1]], atol=2e-5
        )
        del model
        np.testing.assert_allclose(first, expected[:1], atol=2e-5)
        np.testing.assert_allclose(large, expected[indices], atol=2e-5)
        np.testing.assert_allclose(last, expected[1:2], atol=2e-5)

    def test_atomic_extreme_covers(self):
        # Includes a depth-14 path, a zero cover and a tiny cover product.
        # Deterministic mode integrates each path separately.
        paths = []
        for i, z in enumerate((0.75, 0.5, 0.0, 0.25, 1e-39, 0.375, 0.625, 0.875)):
            depth = 14 if i == 0 else 10
            edges = [(j, z if j == 0 else 0.5, 0, inf, False) for j in range(depth)]
            paths.append((i % 2, 1.0 / (i + 1), edges))
        X = np.vstack((-np.eye(14), np.zeros(14))).astype(np.float32)
        options = dict(num_features=14, num_groups=2, intercepts=[0, 0])
        model = MetalTreeExplainer.from_paths(_records(paths), **options)
        reference = MetalTreeExplainer.from_paths(
            _records(paths), accumulation="deterministic", **options
        )
        np.testing.assert_allclose(model(X), reference(X), atol=2e-6)

    def test_xgboost_fixture_and_default(self):
        fixture = ROOT / "tests" / "fixtures" / "multiclass-3"
        X = np.loadtxt(fixture / "X.csv", delimiter=",", dtype=np.float32)[:8]
        expected = np.loadtxt(fixture / "expected_contribs.csv", delimiter=",")[:8]
        expected = expected.reshape(8, 3, 11)

        def load(accumulation="deterministic", **options):
            return MetalTreeExplainer.from_xgboost(
                fixture / "model.json", accumulation=accumulation, **options
            )

        default = load(tree_kernel="compact")
        self.assertEqual(default.quadrature_points, 2)
        actual = default(X)
        self.assertEqual(default.last_timings["tree_kernel"], "pathwise")
        explicit = load(algorithm="quadrature", tree_kernel="auto")
        np.testing.assert_array_equal(actual, explicit(X))
        np.testing.assert_allclose(actual, expected, atol=2e-5)

        classic = load(algorithm="treeshap", accumulation="atomic", tree_kernel="fused")
        self.assertEqual(classic.quadrature_points, 0)
        np.testing.assert_allclose(classic(X), expected, atol=2e-5)
        self.assertEqual(classic.last_timings["tree_kernel"], "pathwise")

        grouped = load(accumulation="simdgroup", tree_kernel="compact")
        np.testing.assert_allclose(grouped(X), expected, atol=2e-5)
        self.assertEqual(grouped.last_timings["tree_kernel"], "pathwise")

    def test_bias_only_and_invalid_algorithm(self):
        options = dict(num_features=1, num_groups=1, intercepts=[0.25])
        with self.assertRaisesRegex(ValueError, "algorithm"):
            MetalTreeExplainer.from_paths([], algorithm="other", **options)
        with self.assertRaisesRegex(ValueError, "tree_kernel"):
            MetalTreeExplainer.from_paths([], tree_kernel="other", **options)
        for paths, bias in [([], 0.25), ([(0, 0.5, [])], 0.75)]:
            model = MetalTreeExplainer.from_paths(
                _records(paths),
                algorithm="quadrature",
                **options,
            )
            self.assertEqual(model.quadrature_points, 0)
            with self.assertRaises(AttributeError):
                model.quadrature_points = 8
            np.testing.assert_array_equal(model([[1.0]]), [[0, bias]])
            self.assertEqual(model.last_timings["tree_kernel"], "none")


if __name__ == "__main__":
    unittest.main()
