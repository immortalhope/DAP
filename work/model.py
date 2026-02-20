import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNModel(nn.Module):
    """
    Reusable GCN for molecular property regression.
    Supports both transductive (node-level) and inductive (graph-level) learning.
    """

    def __init__(self, in_dim, hidden_dim=128, out_dim=1,
                 num_layers=2, dropout=0.2):
        super().__init__()

        self.dropout = dropout

        # ----- Build GCN layers -----
        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)

        for in_d, out_d in zip(dims, dims[1:] + [hidden_dim]):
            layers.append(GCNConv(in_d, out_d))

        self.convs = nn.ModuleList(layers)

        # Final prediction layer
        self.head = nn.Linear(hidden_dim, out_dim)

    # ============================================================
    # Forward propagation
    # ============================================================
    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_weight = (
            data.edge_attr.squeeze()
            if data.edge_attr is not None
            else None
        )

        h = x
        for conv in self.convs:
            h = conv(h, edge_index, edge_weight=edge_weight)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        out = self.head(h)
        return out.squeeze()  # [N] for transductive, [num_nodes_in_batch] for inductive

    # ============================================================
    # Transductive masked loss
    # ============================================================
    def compute_loss(self, preds, y, mask):
        preds = preds[mask]
        y = y[mask]
        return F.mse_loss(preds, y)

    # ============================================================
    # Inductive loss (graph-level, no masking)
    # ============================================================
    def compute_ind_loss(self, preds, y):
        return F.mse_loss(preds, y)

    # ============================================================
    # Prediction helper
    # ============================================================
    def predict(self, data):
        self.eval()
        with torch.no_grad():
            return self.forward(data)
