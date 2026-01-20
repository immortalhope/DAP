import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCNModel(nn.Module):
    """
    Reusable GCN for transductive molecular property prediction.
    Supports regression and binary classification.
    """

    def __init__(self, in_dim, hidden_dim=128, out_dim=1,
                 num_layers=2, dropout=0.2, task="regression"):
        super().__init__()

        assert task in ["regression", "classification"]
        self.task = task
        self.dropout = dropout

        # ----- Build GCN layers -----
        layers = []
        dims = [in_dim] + [hidden_dim] * (num_layers - 1)

        for in_d, out_d in zip(dims, dims[1:] + [hidden_dim]):
            layers.append(GCNConv(in_d, out_d))

        self.convs = nn.ModuleList(layers)

        # Final prediction layer (linear)
        self.head = nn.Linear(hidden_dim, out_dim)

    # ============================================================
    # Forward propagation
    # ============================================================
    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_weight = data.edge_attr.squeeze() if data.edge_attr is not None else None

        h = x
        for conv in self.convs:
            h = conv(h, edge_index, edge_weight=edge_weight)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        out = self.head(h)

        if self.task == "regression":
            return out.squeeze()  # shape [N]
        else:  # binary classification
            return out.squeeze()  # logits — apply sigmoid outside

    # ============================================================
    # Masked loss helper
    # ============================================================
    def compute_loss(self, preds, y, mask):
        preds = preds[mask]
        y = y[mask]

        if self.task == "regression":
            return F.mse_loss(preds, y)

        elif self.task == "classification":
            return F.binary_cross_entropy_with_logits(preds, y.float())


    def compute_ind_loss(self, preds, y):
        """
        Compute loss for inductive learning where all nodes in batch are labeled.
        No masking needed.
        """
        if self.task == "regression":
            return F.mse_loss(preds, y)
        elif self.task == "classification":
            return F.binary_cross_entropy_with_logits(preds, y.float())

    # ============================================================
    # Predict function (no grad, eval mode)
    # ============================================================
    def predict(self, data):
        self.eval()
        with torch.no_grad():
            out = self.forward(data)
            if self.task == "classification":
                return torch.sigmoid(out)
            else:
                return out
