from __future__ import annotations

import numpy as np
import shap


def explain_pipeline_prediction(bundle, features, max_features: int = 5):
    """Return SHAP feature attributions for one transformed transaction."""

    # The production artifact is a dictionary containing
    # the preprocessor and trained model.
    if isinstance(bundle, dict):
        preprocessor = bundle["preprocessor"]
        model = bundle["model"]
    else:
        # Backward compatibility for a sklearn Pipeline artifact.
        preprocessor = bundle.named_steps["preprocessor"]
        model = bundle.named_steps["model"]

    transformed = preprocessor.transform(features)
    feature_names = preprocessor.get_feature_names_out().tolist()

    if hasattr(model, "get_booster"):
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.Explainer(
            model,
            transformed,
            feature_names=feature_names,
        )

    shap_values = explainer.shap_values(transformed)

    if isinstance(shap_values, list):
        values = np.asarray(shap_values[-1]).reshape(-1)
    else:
        values = np.asarray(shap_values).reshape(-1)

    order = np.argsort(np.abs(values))[::-1][:max_features]

    return [
        {
            "feature": feature_names[i],
            "impact": float(values[i]),
        }
        for i in order
    ]
