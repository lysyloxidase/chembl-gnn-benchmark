import torch
from torch_geometric.data import Data, InMemoryDataset
from rdkit import Chem
import pandas as pd
import numpy as np
import os

# Atom and bond feature extractors
def atom_features(atom):
    return [
        atom.GetAtomicNum(),
        atom.GetDegree(),
        atom.GetFormalCharge(),
        atom.GetNumRadicalElectrons(),
        atom.GetIsAromatic(),
        atom.GetImplicitValence(),
    ]

def bond_features(bond):
    return [
        bond.GetBondTypeAsDouble(),
        bond.GetIsAromatic(),
        bond.GetIsConjugated(),
        bond.IsInRing()
    ]

class ChEMBLDataset(InMemoryDataset):
    def __init__(self, root, csv_path, transform=None, pre_transform=None):
        self.csv_path = csv_path
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return [self.csv_path]

    @property
    def processed_file_names(self):
        return ['data.pt']

    def process(self):
        df = pd.read_csv(self.csv_path)
        data_list = []
        
        for idx, row in df.iterrows():
            smiles = row['smiles']
            target = row['pIC50']
            
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
                
            # Node features
            x = []
            for atom in mol.GetAtoms():
                x.append(atom_features(atom))
            x = torch.tensor(x, dtype=torch.float)
            
            # Edges
            edge_indices, edge_attrs = [], []
            for bond in mol.GetBonds():
                i = bond.GetBeginAtomIdx()
                j = bond.GetEndAtomIdx()
                
                # Undirected graph
                edge_indices += [[i, j], [j, i]]
                attr = bond_features(bond)
                edge_attrs += [attr, attr]
                
            edge_index = torch.tensor(edge_indices).t().to(torch.long).view(2, -1)
            edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
            
            y = torch.tensor([target], dtype=torch.float)
            
            data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
            data_list.append(data)
            
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
