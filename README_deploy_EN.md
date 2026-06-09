# JOA Early Improvement Risk Prediction Model - Streamlit Deployment

This package contains the online Streamlit version of the current selected-variable JOA prediction model.

## Files

- `app.py`: Streamlit application
- `model_data_current.json`: embedded KNN model data and preprocessing parameters
- `requirements.txt`: Python dependencies

## Deployment on Streamlit Community Cloud

1. Create a new GitHub repository.
2. Upload `app.py`, `model_data_current.json`, and `requirements.txt` to the repository root.
3. Open Streamlit Community Cloud.
4. Choose **New app**.
5. Select your GitHub repository.
6. Set the main file path as:

```text
app.py
```

7. Click **Deploy**.

## Model information

- Final model: NeighborMethod / K-nearest neighbors
- Outcome: early JOA improvement rate <50%
- Validation AUC: 0.928 (0.911-0.945)
- Decision threshold: 0.50

## Important note

This model is for academic research and clinical decision support. It should not replace physician judgment or local clinical protocols.
