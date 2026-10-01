# Models104.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, HeteroConv


class HeteroRGCN(nn.Module):
    """
    Flexible hetero-GNN using per-relation SAGEConv inside HeteroConv.
    - in_dim: input dim used for user nodes
    - tweet_in_dim: input dim for tweet nodes (if None, uses in_dim)
    - hidden_dim: hidden size
    - out_dim: classifier output dim (2 for binary)
    - num_layers: number of hetero conv layers (must match hop_length used by NeighborLoader)
    - dropout: dropout probability
    - use_residual: add residual connections when True
    - use_layernorm: add LayerNorm per node type when True
    """
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        out_dim: int = 2,
        num_layers: int = 3,
        dropout: float = 0.3,
        tweet_in_dim: int = None,
        use_residual: bool = True,
        use_layernorm: bool = True,
    ):
        super().__init__()
        self.dropout = dropout
        self.num_layers = int(num_layers)
        tweet_in_dim = in_dim if tweet_in_dim is None else tweet_in_dim
        self.hidden_dim = hidden_dim
        self.use_residual = use_residual
        self.use_layernorm = use_layernorm

        # Input projection per node type (raw -> hidden)
        self.lin_in = nn.ModuleDict({
            'user':  nn.Linear(in_dim, hidden_dim),
            'tweet': nn.Linear(tweet_in_dim, hidden_dim),
        })

        # Mid linear per node type (hidden -> hidden) applied after activation
        self.lin_mid = nn.ModuleDict({
            'user':  nn.Linear(hidden_dim, hidden_dim),
            'tweet': nn.Linear(hidden_dim, hidden_dim),
        })

        # Optional LayerNorm per node type
        if use_layernorm:
            self.ln = nn.ModuleDict({
                'user':  nn.LayerNorm(hidden_dim),
                'tweet': nn.LayerNorm(hidden_dim),
            })
        else:
            self.ln = None

        # Build hetero conv layers (SAGEConv per relation)
        self.convs = nn.ModuleList()
        for _ in range(self.num_layers):
            self.convs.append(
                HeteroConv({
                    ('user','tweets','tweet'):     SAGEConv(hidden_dim, hidden_dim),
                    ('tweet','rev_tweets','user'): SAGEConv(hidden_dim, hidden_dim),
                }, aggr='sum')
            )

        # If residuals and dims mismatch, provide a linear skip proj (hidden->hidden not needed here)
        # Final classifier over user nodes
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def forward(self, x_dict, edge_index_dict):
        # Input projection + ReLU
        x_dict = {
            nt: F.relu(self.lin_in[nt](x))
            for nt, x in x_dict.items()
        }

        # Save for residuals
        prev = {nt: x.clone() for nt, x in x_dict.items()}

        # Apply N hetero-conv layers
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)                 # hetero conv per relation
            x_dict = {nt: F.elu(h) for nt, h in x_dict.items()}   # activation

            if self.use_layernorm:
                x_dict = {nt: self.ln[nt](h) for nt, h in x_dict.items()}

            x_dict = {
                nt: F.dropout(h, p=self.dropout, training=self.training)
                for nt, h in x_dict.items()
            }

            x_dict = {
                nt: F.relu(self.lin_mid[nt](h))
                for nt, h in x_dict.items()
            }

            if self.use_residual:
                # Add residual (skip) from previous layer (or input projection for first layer)
                x_dict = {nt: x_dict[nt] + prev[nt] for nt in x_dict.keys()}
                prev = {nt: x_dict[nt].clone() for nt in x_dict.keys()}

        # Readout on user nodes
        return self.classifier(x_dict['user'])
