# Architecture

```text
User -> Streamlit -> FastAPI -> Feature Engineering -> Saved ML Pipeline -> Risk Decision
                                         |                         |
                                         +---- SHAP ---------------+
                                         |
                                      PostgreSQL
```

Training is separate from inference. The same feature engineering module is used by training and API inference.
