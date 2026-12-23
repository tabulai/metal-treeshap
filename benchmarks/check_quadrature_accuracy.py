#!/usr/bin/env python3
"""Check deep-path SHAP against symmetry with the same model on all three engines."""

import json

import numpy as np
import xgboost as xgb

from metal_treeshap import MetalTreeExplainer


def and_tree(d, z):
    # Use a stump for the current XGBoost schema, then replace its nodes with a chain.
    # Each right edge takes fraction z of the cover. Only the final leaf is nonzero.
    X = np.vstack([np.ones(d), np.zeros(d)]).astype("f")
    data = xgb.DMatrix(X, label=[1.0, 0.0], nthread=2)
    model = xgb.train(
        dict(max_depth=1, base_score=0.0, eta=1.0, reg_lambda=0, nthread=2), data, 1
    )
    raw = json.loads(model.save_raw(raw_format="json"))
    tree = raw["learner"]["gradient_booster"]["model"]["trees"][0]
    n = 2 * d + 1
    tree["tree_param"]["num_nodes"] = str(n)
    tree.update(
        base_weights=[0.0] * n,
        default_left=[0] * n,
        split_type=[0] * n,
        loss_changes=[0.0] * n,
        parents=[2147483647] + [2 * (i // 2) for i in range(n - 1)],
        left_children=[-1] * n,
        right_children=[-1] * n,
        split_conditions=[0.0] * n,
        split_indices=[0] * n,
        sum_hessian=[1.0] * n,
    )
    for i in range(d):
        k = 2 * i
        tree["left_children"][k] = k + 1
        tree["right_children"][k] = k + 2
        tree["split_indices"][k] = i
        tree["split_conditions"][k] = 0.5
        tree["base_weights"][k] = z ** (d - i)
        tree["sum_hessian"][k + 1] = (1 - z) * z**i
        tree["sum_hessian"][k + 2] = z ** (i + 1)
    tree["base_weights"][-1] = tree["split_conditions"][-1] = 1.0
    b = xgb.Booster(params={"nthread": 2})
    b.load_model(bytearray(json.dumps(raw), encoding="utf-8"))
    return b, data, X


def main():
    depth, z = 31, 1 / 16
    model, data, X = and_tree(depth, z)
    np.testing.assert_array_equal(model.predict(data, output_margin=True), [1.0, 0.0])
    # On the all-right row every feature has the same marginal effect.
    bias = z**depth
    share = (1.0 - bias) / depth
    results = {"cpu": model.predict(data, pred_contribs=True)[0]}
    for name in ("treeshap", "auto", "fused", "compact"):
        options = {"algorithm": name} if name == "treeshap" else {"tree_kernel": name}
        explainer = MetalTreeExplainer.from_xgboost(model, **options)
        results[name] = explainer(X)[0]
        if name in ("fused", "compact") and explainer.last_timings["tree_kernel"] != name:
            raise AssertionError(f"Expected the {name} tree kernel")

    print(f"XGBoost {xgb.__version__}, depth {depth}, expected share {share:.12g}")
    for name, values in results.items():
        row = values.astype(np.float64)
        error = np.abs(row[:-1] - share).max()
        print(f"{name:12}  sum {row.sum():.12g}  max feature error {error:.6g}")
        # XGBoost's quadrature order varies by version. Report its error independently.
        if name != "cpu":
            np.testing.assert_allclose(row[:-1], share, atol=1e-6, rtol=0)
            np.testing.assert_allclose(row[-1], bias, atol=0, rtol=1e-5)


if __name__ == "__main__":
    main()
