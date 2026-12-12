# Model Card

## Intended use
Educational fraud-risk scoring prototype for a portfolio project.

## Data
PaySim synthetic mobile-money transactions.

## Important limitations
- Synthetic data does not represent a real bank's customer population.
- The bundled model artifact is a smoke-test model and must not be presented as the real project result.
- Production fraud systems need broader signals, drift monitoring, human review, controls, and domain validation.

## Explainability
SHAP values are model-based feature attributions. They do not prove that a feature causally caused fraud.
