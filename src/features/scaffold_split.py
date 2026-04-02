import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
import numpy as np
import argparse
import os

def generate_scaffold(smiles, include_chirality=False):
    """Compute the Bemis-Murcko scaffold for a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    return scaffold

def scaffold_split(df, fractions=(0.8, 0.1, 0.1), seed=42):
    """
    Split a dataset by scaffold.
    Based on the DeepChem implementation.
    """
    assert sum(fractions) == 1.0
    
    # 1. Generate scaffolds
    scaffolds = defaultdict(list)
    for i, smiles in enumerate(df['smiles']):
        scaffold = generate_scaffold(smiles)
        if scaffold not in scaffolds:
            scaffolds[scaffold] = []
        scaffolds[scaffold].append(i)
        
    # Sort scaffolds by size (descending) to ensure we get large scaffolds in train
    # or just sort by a deterministic seed. For robust evaluation we sort by size.
    scaffold_sets = [scaffold_set for (scaffold, scaffold_set) in sorted(
        scaffolds.items(), key=lambda x: (len(x[1]), x[0]), reverse=True)]
    
    train_cutoff = fractions[0] * len(df)
    valid_cutoff = (fractions[0] + fractions[1]) * len(df)
    
    train_idx, valid_idx, test_idx = [], [], []
    
    # Optional: shuffle scaffold sets within the same size groups? We just use sorted.
    for scaffold_set in scaffold_sets:
        if len(train_idx) + len(scaffold_set) > train_cutoff:
            if len(train_idx) + len(valid_idx) + len(scaffold_set) > valid_cutoff:
                test_idx.extend(scaffold_set)
            else:
                valid_idx.extend(scaffold_set)
        else:
            train_idx.extend(scaffold_set)
            
    return df.iloc[train_idx], df.iloc[valid_idx], df.iloc[test_idx]

def run_split(input_path, output_dir):
    print(f"Loading {input_path}")
    df = pd.read_csv(input_path)
    
    print("Performing scaffold split (80/10/10)...")
    train, valid, test = scaffold_split(df)
    
    print(f"Train: {len(train)}, Valid: {len(valid)}, Test: {len(test)}")
    
    os.makedirs(output_dir, exist_ok=True)
    train.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    valid.to_csv(os.path.join(output_dir, "valid.csv"), index=False)
    test.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    print(f"Splits saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/lox_cleaned.csv", help="Input cleaned CSV path")
    parser.add_argument("--outdir", default="data/splits", help="Output directory for splits")
    args = parser.parse_args()
    run_split(args.input, args.outdir)
