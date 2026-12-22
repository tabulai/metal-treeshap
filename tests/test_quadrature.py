#!/usr/bin/env python3
"""Installed-wheel checks for the Metal quadrature backend."""

from __future__ import annotations

import os
import unittest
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
    for mask in range(1 << n):
        for group, value, edges in paths:
            contribution = np.full(rows, value, dtype=np.float64)
            for f, z, lo, hi, missing in edges:
                x = X[:, f]
                if mask & (1 << f):
                    contribution *= np.where(np.isnan(x), missing, (lo <= x) & (x < hi))
                else:
                    contribution *= z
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
            (16, 8),
            (17, 16),
            (31, 16),
        ]:
            with self.subTest(depth=depth):
                edges = [(f, z, 0, inf, False) for f in range(depth)]
                model = MetalTreeExplainer.from_paths(
                    _records([(0, 1.0, edges)]),
                    num_features=depth,
                    num_groups=1,
                    intercepts=[0],
                    algorithm="quadrature",
                )
                self.assertEqual(model.quadrature_points, points)
                row = model(np.zeros((1, depth), dtype=np.float32))[0]
                np.testing.assert_allclose(row[:-1], (1 - z**depth) / depth, atol=1e-6)
                self.assertAlmostEqual(row[-1], z**depth, places=7)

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

    def test_xgboost_fixture_and_default(self):
        fixture = ROOT / "tests" / "fixtures" / "multiclass-3"
        X = np.loadtxt(fixture / "X.csv", delimiter=",", dtype=np.float32)[:8]
        expected = np.loadtxt(fixture / "expected_contribs.csv", delimiter=",")[:8]
        expected = expected.reshape(8, 3, 11)

        def load(**options):
            return MetalTreeExplainer.from_xgboost(
                fixture / "model.json", accumulation="deterministic", **options
            )

        default = load()
        self.assertEqual(default.quadrature_points, 2)
        actual = default(X)
        explicit = load(algorithm="quadrature")
        np.testing.assert_array_equal(actual, explicit(X))
        np.testing.assert_allclose(actual, expected, atol=2e-5)

        classic = load(algorithm="treeshap")
        self.assertEqual(classic.quadrature_points, 0)
        np.testing.assert_allclose(classic(X), expected, atol=2e-5)

    def test_bias_only_and_invalid_algorithm(self):
        options = dict(num_features=1, num_groups=1, intercepts=[0.25])
        with self.assertRaisesRegex(ValueError, "algorithm"):
            MetalTreeExplainer.from_paths([], algorithm="other", **options)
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


if __name__ == "__main__":
    unittest.main()
