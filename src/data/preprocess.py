import pandas as pd
from rdkit import Chem
import numpy as np
import argparse
import os

def standardize_smiles(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol)
    except:
        pass
    return None

def preprocess_chembl_data(input_path, output_path):
    print(f"Loading data from {input_path}")
    df = pd.read_csv(input_path)
    
    initial_len = len(df)
    
    # 1. Filter out missing smiles and standard_value
    df = df.dropna(subset=['canonical_smiles', 'standard_value'])
    print(f"Dropped {initial_len - len(df)} rows due to missing SMILES or Activity value.")
    
    # 2. Filter out non-numeric standard_value
    df['standard_value'] = pd.to_numeric(df['standard_value'], errors='coerce')
    df = df.dropna(subset=['standard_value'])
    
    # 3. Keep only molecules where the unit is nM (frequently the case in ChEMBL) 
    # and activity relation is exact or approximate (=)
    # Be more permissive here for MVP
    df = df[df['standard_value'] > 0]
    
    # 4. Standardise SMILES
    print("Standardizing SMILES...")
    df['smiles'] = df['canonical_smiles'].apply(standardize_smiles)
    df = df.dropna(subset=['smiles'])
    
    # 5. Handle duplicates (take the median activity per canonical SMILES)
    print("Handling duplicates...")
    df = df.groupby('smiles').agg({'standard_value': 'median'}).reset_index()
    
    # 6. Convert to pIC50 (standard_value is typically in nM for IC50)
    # pIC50 = -log10(IC50 in M) = 9 - log10(IC50 in nM)
    df['pIC50'] = 9 - np.log10(df['standard_value'])
    
    print(f"Final dataset size: {len(df)}")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Cleaned data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/lox_data.csv", help="Input CSV path")
    parser.add_argument("--output", default="data/processed/lox_cleaned.csv", help="Output CSV path")
    args = parser.parse_args()
    preprocess_chembl_data(args.input, args.output)
