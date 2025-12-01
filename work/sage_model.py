import torch
from torch import nn
from torch_geometric.nn import SAGEConv

class SAGEModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index).relu()
        x = self.dropout(x)
        x = self.conv2(x, edge_index).relu()
        x = self.dropout(x)
        return self.lin(x)

    def predict(self, x, edge_index, threshold=0.5, return_logits=False):
        """
        Run inference on x, edge_index.

        Parameters
        ----------
        x : torch.Tensor
            Node features.
        edge_index : torch.Tensor
            Graph edges.
        threshold : float
            Classification threshold for binary output.
        return_logits : bool
            If True → return raw logits.
            If False → return probabilities or binary predictions.

        Returns
        -------
        torch.Tensor
            - logits if return_logits=True
            - probabilities if out_channels=1
            - class predictions if out_channels=1
            - softmax probabilities if out_channels>1
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x, edge_index).squeeze()

            if return_logits:
                return logits

            # Binary classification case
            if logits.dim() == 1:
                probs = torch.sigmoid(logits)
                preds = (probs >= threshold).float()
                return probs, preds

            # Multi-class (softmax)
            probs = torch.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)
            return probs, preds
