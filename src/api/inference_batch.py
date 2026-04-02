import requests
import pandas as pd
import argparse
import sys

def batch_inference(input_csv, endpoint_url="http://127.0.0.1:8000/predict"):
    print(f"Loading SMILES from {input_csv}")
    df = pd.read_csv(input_csv)
    
    if 'smiles' not in df.columns:
        print("Error: CSV must contain a 'smiles' column")
        sys.exit(1)
        
    smiles_list = df['smiles'].tolist()
    
    print(f"Sending {len(smiles_list)} molecules to {endpoint_url}")
    try:
        response = requests.post(endpoint_url, json={"smiles": smiles_list, "mc_samples": 30})
        response.raise_for_status()
    except Exception as e:
        print(f"Error querying API: {e}")
        sys.exit(1)
        
    results = response.json()
    
    preds, uncs, errors = [], [], []
    for r in results:
        preds.append(r.get('pIC50_pred'))
        uncs.append(r.get('uncertainty_std'))
        errors.append(r.get('error'))
        
    df['predicted_pIC50'] = preds
    df['uncertainty'] = uncs
    df['error'] = errors
    
    out_path = input_csv.replace(".csv", "_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"Predictions saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input CSV file with 'smiles' column")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict", help="API Endpoint URL")
    args = parser.parse_args()
    batch_inference(args.input, args.url)
