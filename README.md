# HydraVault H2

HydraVault H2 is a Streamlit platform for hydrogen storage material exploration and wt% prediction.

## Features

- Two-page Streamlit interface
- Hydrogen storage themed home page
- Formula builder with periodic table selection
- Stoichiometric editing for custom compounds
- ONNX-based wt% prediction
- Circular tank visualization for predicted storage capacity
- Condition effect graph for heat, temperature, and pressure

## Main Files

- `streamlit_app.py` - main Streamlit application
- `xgboost_hydrogen_model.onnx` - prediction model
- `xgboost_feature_mapping.json` - feature mapping for model inputs
- `final_hydrogen_training_dataset_with_fractions1.csv` - training feature dataset
- `final_hydrogen_training_dataset_with_fractions.csv` - companion dataset

## Run Locally

```bash
streamlit run streamlit_app.py
```

## Python Requirements

- streamlit
- onnxruntime
- pandas
- numpy
- pymatgen
- matminer

## Suggested GitHub Repository Name

`hydravault-h2`

## Notes

This repository includes the Streamlit app, model files, and datasets used by the platform.
