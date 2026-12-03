"""GAT and GraphSAGE networks used by M1--M5."""

import torch.nn as nn
import torch.nn.functional as F


DEFAULT_GRAPH_LAYERS = 3
SAGE_LAYER_COUNTS = (1, 2, DEFAULT_GRAPH_LAYERS)


class AblationGNN(nn.Module):
    """Project node features through graph convolutions and a linear readout.

    in_channels is the complete input width. The caller, rather than this
    network, decides whether a predicted scalar column is present (M4 has none).
    """

    def __init__(self, in_channels, output_channels, operator='sage',
                 hidden_channels=128, embedding_channels=64, heads=2, dropout=0.0,
                 num_layers=DEFAULT_GRAPH_LAYERS):
        super().__init__()
        from torch_geometric.nn import GATConv, SAGEConv

        if operator not in ('gat', 'sage'):
            raise ValueError('Unknown graph operator: {}'.format(operator))
        if (not isinstance(num_layers, int) or isinstance(num_layers, bool)
                or num_layers not in SAGE_LAYER_COUNTS):
            raise ValueError('The number of graph layers must be one, two or three.')
        if operator == 'gat' and num_layers < 2:
            raise ValueError('The GAT backbone uses two or three graph layers.')
        if heads < 1 or hidden_channels % heads:
            raise ValueError('hidden_channels must be divisible by heads.')
        widths = [in_channels] + [hidden_channels] * (num_layers - 1) + [embedding_channels]
        if operator == 'sage':
            layers = [SAGEConv(in_width, out_width, aggr='mean')
                      for in_width, out_width in zip(widths, widths[1:])]
        else:
            layers = [GATConv(in_width, hidden_channels // heads, heads=heads,
                              concat=True, dropout=dropout) for in_width in widths[:-2]]
            layers.append(GATConv(widths[-2], embedding_channels, heads=heads,
                                  concat=False, dropout=dropout))
        self.convs = nn.ModuleList(layers)
        self.activations = nn.ModuleList([nn.PReLU() for _ in range(len(layers) - 1)])
        self.output = nn.Linear(embedding_channels, output_channels)
        self.dropout = dropout
        self.output_channels = output_channels
        self.operator = operator

    def forward(self, x, edge_index, first_layer_neighbors=None):
        if first_layer_neighbors is not None and self.operator != 'sage':
            raise ValueError('Precomputed first-layer neighbors require GraphSAGE.')
        for index, conv in enumerate(self.convs):
            if index == 0 and first_layer_neighbors is not None:
                x = conv.lin_l(first_layer_neighbors) + conv.lin_r(x)
            else:
                x = conv(x, edge_index)
            if index < len(self.activations):
                x = self.activations[index](x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        output = self.output(x)
        return output.squeeze(-1) if self.output_channels == 1 else output


def build_model(operator, in_channels, output_channels, config):
    return AblationGNN(
        in_channels, output_channels, operator=operator,
        hidden_channels=config['hidden_channels'],
        embedding_channels=config['embedding_channels'],
        heads=config['heads'], dropout=config['dropout'],
        num_layers=config.get('graph_layers', DEFAULT_GRAPH_LAYERS))
