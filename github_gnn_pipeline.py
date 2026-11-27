import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv

# Train on GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)


# ==========================================
# 1. REAL DATASET LOADING (LOCAL)
# ==========================================
def load_github_data():
    print("Loading GitHub dataset files...", flush=True)

    # 1. Load Target Labels
    target_df = pd.read_csv("musae_git_target.csv")
    target_col = [c for c in target_df.columns if c not in ["id", "name"]][0]
    y = torch.tensor(target_df[target_col].values, dtype=torch.long)
    num_nodes = len(target_df)

    # 2. Load Edges (Mutual Followers)
    edges_df = pd.read_csv("musae_git_edges.csv")
    src = edges_df.iloc[:, 0].values
    dst = edges_df.iloc[:, 1].values
    # Make undirected (add reverse edges) for standard GCN message passing
    edge_index = torch.tensor(
        np.array([np.concatenate([src, dst]), np.concatenate([dst, src])]),
        dtype=torch.long,
    )

    # 3. Load Features from JSON
    with open("musae_git_features.json", "r") as f:
        features_dict = json.load(f)

    max_feat = max(
        max(indices) for indices in features_dict.values() if len(indices) > 0
    )
    num_features = max_feat + 1

    x = torch.zeros((num_nodes, num_features), dtype=torch.float)
    for node_id_str, feat_indices in features_dict.items():
        node_id = int(node_id_str)
        if node_id < num_nodes and len(feat_indices) > 0:
            x[node_id, feat_indices] = 1.0

    print(
        f"Dataset Loaded! Nodes: {num_nodes}, Features: {num_features}, Undirected Edges: {edge_index.shape[1]}",
        flush=True,
    )
    return x, y, edge_index


# ==========================================
# 2. HOMOPHILY METRICS
# ==========================================
def compute_homophily_metrics(y, edge_index):
    """
    Computes Edge Homophily and Class-Adjusted Homophily (Lim et al., 2021).
    """
    y_np = y.numpy()
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()

    # Edge homophily: fraction of edges connecting same-class nodes
    same_class = (y_np[src] == y_np[dst]).mean()

    # Class-adjusted homophily accounts for class imbalance
    num_classes = len(np.unique(y_np))
    degrees = np.bincount(src, minlength=len(y_np))
    total_edges = len(src)

    h_adj_num = 0.0
    h_adj_den = 0.0
    for c in range(num_classes):
        class_mask = y_np == c
        d_c = degrees[class_mask].sum()
        p_c = d_c / total_edges

        c_edges = y_np[src] == c
        if c_edges.sum() > 0:
            h_c = (y_np[dst][c_edges] == c).mean()
        else:
            h_c = 0.0

        h_adj_num += p_c * h_c - p_c**2
        h_adj_den += p_c - p_c**2

    h_adj = h_adj_num / h_adj_den if h_adj_den > 0 else 0.0
    print(f"\n--- Graph Homophily Metrics ---")
    print(
        f"Edge Homophily: {same_class:.4f} | Class-Adjusted Homophily: {h_adj:.4f}",
        flush=True,
    )


# ==========================================
# 3. STRATIFIED SPLITS (60 / 20 / 20)
# ==========================================
def create_stratified_splits(y):
    num_nodes = len(y)
    indices = np.arange(num_nodes)
    y_np = y.numpy()

    train_idx, temp_idx, _, y_temp = train_test_split(
        indices, y_np, test_size=0.4, stratify=y_np, random_state=42
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.5, stratify=y_temp, random_state=42
    )

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    return train_mask, val_mask, test_mask


# ==========================================
# 4. FEATURE-ONLY BASELINE (MLP)
# ==========================================
def run_feature_only_baseline(x, y, train_mask, test_mask):
    print("\n--- Training Feature-Only Baseline (MLP) ---", flush=True)
    X_np = x.numpy()
    y_np = y.numpy()

    X_train, y_train = X_np[train_mask.numpy()], y_np[train_mask.numpy()]
    X_test, y_test = X_np[test_mask.numpy()], y_np[test_mask.numpy()]

    mlp = MLPClassifier(
        hidden_layer_sizes=(64,),
        max_iter=30,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(X_train, y_train)

    preds = mlp.predict(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro")
    ml_f1 = f1_score(y_test, preds, pos_label=1)

    print(
        f"Feature-Only MLP -> Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | ML-Class F1: {ml_f1:.4f}",
        flush=True,
    )
    return preds


# ==========================================
# 5. GNN MODEL DEFINITION (GCN)
# ==========================================
class GitHubGCN(nn.Module):

    def __init__(self, in_channels, hidden_channels, out_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        return x


def train_and_evaluate_gcn(data, train_mask, val_mask, test_mask):
    print("\n--- Training GCN Model on GPU ---", flush=True)
    torch.manual_seed(42)
    model = GitHubGCN(
        in_channels=data.num_features, hidden_channels=64, out_channels=2
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()

    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    y = data.y.to(device)
    train_mask_gpu = train_mask.to(device)
    val_mask_gpu = val_mask.to(device)
    test_mask_gpu = test_mask.to(device)

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(1, 151):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[train_mask_gpu], y[train_mask_gpu])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(x, edge_index)
            val_loss = criterion(
                val_out[val_mask_gpu], y[val_mask_gpu]
            ).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = {
                k: v.cpu() for k, v in model.state_dict().items()
            }

        if epoch % 30 == 0:
            print(
                f"Epoch {epoch:03d} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}",
                flush=True,
            )

    model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
    model.eval()
    with torch.no_grad():
        out = model(x, edge_index)
        preds = out.argmax(dim=1)

    y_test = y[test_mask_gpu].cpu().numpy()
    preds_test = preds[test_mask_gpu].cpu().numpy()

    acc = accuracy_score(y_test, preds_test)
    macro_f1 = f1_score(y_test, preds_test, average="macro")
    ml_f1 = f1_score(y_test, preds_test, pos_label=1)

    print(
        f"GCN Model -> Accuracy: {acc:.4f} | Macro-F1: {macro_f1:.4f} | ML-Class F1: {ml_f1:.4f}",
        flush=True,
    )
    return preds_test


# ==========================================
# 6. NEIGHBORHOOD PURITY SUBGROUP ANALYSIS
# ==========================================
def analyze_neighborhood_purity(data, test_mask, baseline_preds, gcn_preds):
    print("\n--- Running Neighborhood Purity Subgroup Analysis ---", flush=True)
    edge_index = data.edge_index.numpy()
    y = data.y.numpy()
    test_indices = torch.where(test_mask)[0].numpy()
    y_test = y[test_indices]

    # Build fast adjacency list
    adj = [[] for _ in range(len(y))]
    for u, v in zip(edge_index[0], edge_index[1]):
        adj[u].append(v)

    purities = np.zeros(len(test_indices))
    for i, u in enumerate(test_indices):
        neighbors = adj[u]
        if len(neighbors) > 0:
            purities[i] = np.mean(y[neighbors] == y[u])
        else:
            purities[i] = 0.0

    bins = [
        ("Low Purity (< 0.50 - Heterophilic)", purities < 0.50),
        ("Medium Purity (0.50 - 0.80)", (purities >= 0.50) & (purities < 0.80)),
        ("High Purity (>= 0.80 - Homophilic)", purities >= 0.80),
    ]

    for label, mask in bins:
        count = mask.sum()
        if count > 0:
            mlp_acc = accuracy_score(y_test[mask], baseline_preds[mask])
            gcn_acc = accuracy_score(y_test[mask], gcn_preds[mask])
            mlp_f1 = f1_score(
                y_test[mask], baseline_preds[mask], average="macro"
            )
            gcn_f1 = f1_score(y_test[mask], gcn_preds[mask], average="macro")
            print(f"{label} (n={count}):")
            print(f"   MLP -> Acc: {mlp_acc:.4f}, Macro-F1: {mlp_f1:.4f}")
            print(
                f"   GCN -> Acc: {gcn_acc:.4f}, Macro-F1: {gcn_f1:.4f}",
                flush=True,
            )


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    x, y, edge_index = load_github_data()
    compute_homophily_metrics(y, edge_index)

    data = Data(x=x, edge_index=edge_index, y=y)
    data.num_features = x.shape[1]

    train_mask, val_mask, test_mask = create_stratified_splits(y)

    baseline_preds = run_feature_only_baseline(x, y, train_mask, test_mask)
    gcn_preds = train_and_evaluate_gcn(data, train_mask, val_mask, test_mask)

    analyze_neighborhood_purity(data, test_mask, baseline_preds, gcn_preds)