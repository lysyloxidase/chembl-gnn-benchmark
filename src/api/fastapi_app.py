from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict
import torch
import torch.nn.functional as F
import numpy as np
import sys
import os

# Add src to path to import GATNet and atom/bond features
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.train_gnn import GATNet
from models.gnn_dataset import atom_features, bond_features
from torch_geometric.data import Data, Batch
from rdkit import Chem

app = FastAPI(title="ChEMBL GNN Benchmark API", description="Predicts LOXL2 pIC50 bioactivity and uncertainty")

# Global device and model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = None

class PredictionRequest(BaseModel):
    smiles: List[str]
    mc_samples: int = 30

class PredictionResponse(BaseModel):
    smiles: str
    pIC50_pred: float
    uncertainty_std: float
    error: str = None

@app.on_event("startup")
def load_model():
    global model
    try:
        # Number of node features from our atom_features function is 6
        model = GATNet(num_node_features=6).to(device)
        model.load_state_dict(torch.load('best_model.pth', map_location=device, weights_only=True))
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Warning: Could not load model: {e}")

def smiles_to_graph(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    
    x = []
    for atom in mol.GetAtoms():
        x.append(atom_features(atom))
    x = torch.tensor(x, dtype=torch.float)
    
    edge_indices, edge_attrs = [], []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_indices += [[i, j], [j, i]]
        attr = bond_features(bond)
        edge_attrs += [attr, attr]
        
    if not edge_indices:
        # Edge case: single atom
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 4), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices).t().to(torch.long).view(2, -1)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

@app.post("/predict", response_model=List[PredictionResponse])
def predict(request: PredictionRequest):
    if model is None:
        raise HTTPException(status_code=500, detail="Model is not loaded.")
        
    results = []
    graphs = []
    valid_indices = []
    
    for i, smi in enumerate(request.smiles):
        data = smiles_to_graph(smi)
        if data is None:
            results.append(PredictionResponse(smiles=smi, pIC50_pred=0.0, uncertainty_std=0.0, error="Invalid SMILES"))
        else:
            graphs.append(data)
            valid_indices.append(i)
            # Placeholder for valid
            results.append(PredictionResponse(smiles=smi, pIC50_pred=0.0, uncertainty_std=0.0))
            
    if not graphs:
        return results
        
    batch = Batch.from_data_list(graphs).to(device)
    
    # MC Dropout inference
    mc_preds = []
    with torch.no_grad():
        for _ in range(request.mc_samples):
            out = model(batch.x, batch.edge_index, batch.batch, use_dropout=True).squeeze(-1)
            mc_preds.append(out.cpu().numpy())
            
    mc_preds = np.array(mc_preds)
    mean_preds = mc_preds.mean(axis=0)
    std_preds = mc_preds.std(axis=0)
    
    for i, idx in enumerate(valid_indices):
        results[idx].pIC50_pred = float(mean_preds[i])
        results[idx].uncertainty_std = float(std_preds[i])
        
    return results

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
