# ChEMBL GNN Benchmark

An end-to-end machine learning pipeline for predicting molecular bioactivity (pIC50) against the Lysyl Oxidase 2 (LOXL2) target from ChEMBL. The project features production-ready practices including scaffold splitting, MLflow tracking, Graph Neural Networks (GNNs) with Epistemic Uncertainty via MC Dropout, and a FastAPI inference server.

## Features

- **Automated Data Retrieval:** Dynamically fetches and processes ChEMBL bioactivity records via the official `chembl_webresource_client`.
- **RDKit Preprocessing:** Standardizes SMILES strings, handles duplicate molecular records, and converts IC50 activities into log-scale pIC50.
- **Scaffold Splitting:** True out-of-distribution generalization testing using Bemis-Murcko scaffolds (80/10/10 split).
- **Extensive Baselines:** Trains structured ML baselines (Random Forest, XGBoost) using Morgan Fingerprints (ECFP4) mapped with SHAP feature interpretability plots.
- **Deep Graph Neural Networks:** Employs a Custom PyTorch Geometric Graph Attention Network (GAT) replacing manual feature engineering with learned graph embeddings.
- **Uncertainty Quantification:** Runs Monte-Carlo Dropout at inference time to ascertain model confidence bounds (Epistemic Uncertainty).
- **MLflow Integration:** Full tracking of model hyper-parameters, loss curves, tests, and models inside a local MLflow tracking server.
- **FastAPI Deployment:** Docker/Prod-ready web server endpoints to execute real-time `.json` and offline `.csv` batch inferences against the trained GNN.

## Directory Structure

```text
chembl-gnn-benchmark/
├── src/
│   ├── api/
│   │   ├── fastapi_app.py        # FastAPI server script
│   │   └── inference_batch.py    # Batch scoring CLI for the web endpoint
│   │
│   ├── data/
│   │   ├── collect_chembl.py     # Pulls data from ChEMBL API
│   │   └── preprocess.py         # Standardizes and builds pIC50s 
│   │
│   ├── features/
│   │   ├── scaffold_split.py     # Deterministic Murcko Scaffolding
│   │   └── fingerprints.py       # Morgan fingerprint extraction
│   │
│   └── models/
│       ├── train_baselines.py    # XGBoost & Random Forest Tracked Training
│       ├── gnn_dataset.py        # PyG graph transformer from SMILES
│       └── train_gnn.py          # PyTorch Geometric GAT implementation
├── .gitignore
└── README.md
```

## Quickstart

### 1. Installation

The codebase has been developed assuming a standard `venv` initialization. Let's create an environment from scratch (Python 3.9+ recommended).

```shell
# Create a venv
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\activate
# Activate it (Linux/Mac)
# source venv/bin/activate

# Install requirements
pip install rdkit pandas chembl_webresource_client scikit-learn xgboost mlflow matplotlib seaborn shap
pip install torch torch_geometric
pip install fastapi uvicorn requests
```

### 2. Running the Pipeline

You must trigger the scripts sequentially to stream data correctly through the modeling phase. Run these commands from the root directory:

```shell
# Step 1: Collect LOXL2 (CHEMBL3714029) activities (Takes ~1-2 min)
python src/data/collect_chembl.py

# Step 2: Clean the data into 'data/processed' folder
python src/data/preprocess.py

# Step 3: Scaffold Split (Train, Valid, Test)
python src/features/scaffold_split.py

# Step 4: Extract ECFP4 Vectors
python src/features/fingerprints.py

# Step 5: Train RF & XGBoost
python src/models/train_baselines.py

# Step 6: Train Deep Graph Attention Network (GNN)
python src/models/train_gnn.py
```

### 3. MLflow Tracking

To benchmark the models, we use a fully automatic MLflow tracking server storing runs inside `./mlruns`.

```shell
# Launch the MLflow UI local server
mlflow ui
```
Navigate your browser to: [http://127.0.0.1:5000](http://127.0.0.1:5000)

### 4. Deploying the API

The project embraces a full production philosophy. Having run the `train_gnn.py` script, a `best_model.pth` is maintained in your directory.

Launch the server utilizing `uvicorn`:

```shell
uvicorn src.api.fastapi_app:app --reload
```
Navigate your browser to [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to access the integrated Swagger GUI to interact with the API, or run the batch inference CLI script given a CSV containing a 'smiles' column:

```shell
python src/api/inference_batch.py --input test_smiles.csv
```
