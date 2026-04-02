import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
from torch_geometric.loader import DataLoader
import numpy as np
import mlflow
import argparse
import os
from .gnn_dataset import ChEMBLDataset

class GATNet(torch.nn.Module):
    def __init__(self, num_node_features, hidden_channels=64, num_layers=3, dropout=0.2):
        super().__init__()
        self.dropout_rate = dropout
        self.convs = torch.nn.ModuleList()
        self.convs.append(GATConv(num_node_features, hidden_channels))
        
        for _ in range(num_layers - 1):
            self.convs.append(GATConv(hidden_channels, hidden_channels))
            
        self.lin = torch.nn.Linear(hidden_channels, 1)

    def forward(self, x, edge_index, batch, use_dropout=False):
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            # Use functional dropout to force dropout during inference (MC Dropout)
            x = F.dropout(x, p=self.dropout_rate, training=self.training or use_dropout)
            
        x = global_mean_pool(x, batch)
        # Apply dropout to the pooled features too
        x = F.dropout(x, p=self.dropout_rate, training=self.training or use_dropout)
        
        return self.lin(x)

def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data.x, data.edge_index, data.batch).squeeze(-1)
        loss = F.mse_loss(out, data.y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * data.num_graphs
    return total_loss / len(loader.dataset)

@torch.no_grad()
def eval_model(model, loader, device, return_preds=False, mc_dropout_samples=30):
    model.eval()
    total_error = 0
    
    all_preds, all_y = [], []
    all_unc = []
    
    for data in loader:
        data = data.to(device)
        out = model(data.x, data.edge_index, data.batch).squeeze(-1)
        total_error += F.l1_loss(out, data.y, reduction='sum').item()
        
        if return_preds:
            # MC Dropout
            mc_preds = []
            for _ in range(mc_dropout_samples):
                mc_out = model(data.x, data.edge_index, data.batch, use_dropout=True).squeeze(-1)
                mc_preds.append(mc_out.cpu().numpy())
            mc_preds = np.array(mc_preds)
            mean_preds = mc_preds.mean(axis=0)
            std_preds = mc_preds.std(axis=0)  # epistemic uncertainty
            
            all_preds.extend(mean_preds)
            all_unc.extend(std_preds)
            all_y.extend(data.y.cpu().numpy())
            
    if return_preds:
        return total_error / len(loader.dataset), np.array(all_preds), np.array(all_y), np.array(all_unc)
    return total_error / len(loader.dataset)

def run_gnn_training(splits_dir, epochs=50):
    mlflow.set_experiment("ChEMBL_LOX_Benchmark")
    
    # Process & Load datasets
    print("Preparing datasets (processing graphs)...")
    train_dataset = ChEMBLDataset(root=os.path.join(splits_dir, 'train_pt'), csv_path=os.path.join(splits_dir, 'train.csv'))
    valid_dataset = ChEMBLDataset(root=os.path.join(splits_dir, 'valid_pt'), csv_path=os.path.join(splits_dir, 'valid.csv'))
    test_dataset = ChEMBLDataset(root=os.path.join(splits_dir, 'test_pt'), csv_path=os.path.join(splits_dir, 'test.csv'))

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    num_node_features = train_dataset[0].x.size(1)
    model = GATNet(num_node_features).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print("Starting Training...")
    with mlflow.start_run(run_name="GATNet_MCDropout"):
        mlflow.log_params({"epochs": epochs, "batch_size": 32, "model": "GAT", "dropout": 0.2})
        
        best_val_mae = float('inf')
        for epoch in range(1, epochs + 1):
            loss = train(model, train_loader, optimizer, device)
            val_mae = eval_model(model, valid_loader, device)
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                torch.save(model.state_dict(), 'best_model.pth')
            print(f'Epoch: {epoch:03d}, Loss: {loss:.4f}, Val MAE: {val_mae:.4f}')

        # Load best and evaluate on test set with uncertainty
        model.load_state_dict(torch.load('best_model.pth', weights_only=True))
        test_mae, tf_preds, tf_y, tf_unc = eval_model(model, test_loader, device, return_preds=True)
        
        test_rmse = np.sqrt(np.mean((tf_preds - tf_y)**2))
        
        print(f'Test RMSE: {test_rmse:.4f}, Test MAE: {test_mae:.4f}')
        print(f'Average Test Uncertainty (StdDev): {np.mean(tf_unc):.4f}')
        
        mlflow.log_metrics({
            "test_rmse": test_rmse, 
            "test_mae": test_mae,
            "avg_uncertainty": np.mean(tf_unc)
        })
        
        mlflow.pytorch.log_model(model, "model")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/splits", help="Splits directory")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    args = parser.parse_args()
    run_gnn_training(args.input, args.epochs)
