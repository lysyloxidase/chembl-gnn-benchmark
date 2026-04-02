import pandas as pd
from chembl_webresource_client.new_client import new_client
import argparse
import os

def collect_data(target_chembl_id="CHEMBL3714029", output_path="data/raw/lox_data.csv"):
    print(f"Using Target ID: {target_chembl_id} (LOX/LOXL2)")
    
    # Fetch bioactivities for this target (IC50)
    activity = new_client.activity
    # Limit to 2000 records to prevent long hangs and speed up MVP benchmark
    res = activity.filter(target_chembl_id=target_chembl_id, standard_type="IC50")[0:2000]
    
    print("Fetching activities...")
    df = pd.DataFrame.from_dict(res)
    
    if df.empty:
        print("No IC50 activities found.")
        return
        
    print(f"Retrieved {len(df)} activity records.")
    
    # Save to raw
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", default="CHEMBL3714029", help="Target ChEMBL ID")
    parser.add_argument("--output", default="data/raw/lox_data.csv", help="Output CSV path")
    args = parser.parse_args()
    collect_data(args.query, args.output)
