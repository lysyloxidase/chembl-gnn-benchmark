import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import numpy as np
import argparse
import os

def generate_fingerprints(smiles_list, radius=2, n_bits=2048):
    """Generate Morgan Fingerprints (ECFP4) as numpy arrays."""
    X = []
    valid_indices = []
    
    for i, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            # Generate fingerprint
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
            arr = np.zeros((1,), dtype=int)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            X.append(arr)
            valid_indices.append(i)
            
    return np.array(X), valid_indices

def run_feature_generation(input_dir, output_dir):
    print("Generating ECFP4 Fingerprints...")
    
    os.makedirs(output_dir, exist_ok=True)
    
    for split in ['train', 'valid', 'test']:
        path = os.path.join(input_dir, f"{split}.csv")
        if not os.path.exists(path):
            continue
        
        df = pd.read_csv(path)
        X, valid_indices = generate_fingerprints(df['smiles'].values)
        
        # Filter df to match valid fingerprints
        df_valid = df.iloc[valid_indices].reset_index(drop=True)
        y = df_valid['pIC50'].values
        
        # Save X and y
        np.save(os.path.join(output_dir, f"X_{split}.npy"), X)
        np.save(os.path.join(output_dir, f"y_{split}.npy"), y)
        print(f"{split.capitalize()}: X shape {X.shape}, y shape {y.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/splits", help="Input directory with splits")
    parser.add_argument("--outdir", default="data/features", help="Output directory for numpy features")
    args = parser.parse_args()
    run_feature_generation(args.input, args.outdir)
