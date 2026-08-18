import torch
import torch.nn as nn
import dgl
from dgllife.model import GCN, GAT
import copy
from src.models.encoders import MLP


class MolEnc(nn.Module):

    def __init__(self,
                 args,
                 in_dim,):
        super().__init__()

        self.return_emb = False

        if args.model == 'crossAttenContrastive':
            self.return_emb = True
        if args['use_attn_class']:
            self.return_emb = True

        dropout = [args.gnn_dropout for _ in range(len(args.gnn_channels))]
        batchnorm = [True for _ in range(len(args.gnn_channels))]
        if args.gnn_type == 'gcn':
            self.GNN = GCN(in_dim, args.gnn_channels, batchnorm = batchnorm, dropout = dropout)
        elif args.gnn_type == 'gat':
            self.GNN = GAT(in_dim, args.gnn_channels, args.attn_heads)

        
        if not self.return_emb:
            self.pool = dgl.nn.pytorch.glob.MaxPooling()

        self.fc1_graph = nn.Linear(args.gnn_channels[len(args.gnn_channels) - 1], args.gnn_hidden_dim * 2)
        self.fc2_graph = nn.Linear(args.gnn_hidden_dim * 2, args.final_embedding_dim)

        self.dropout = nn.Dropout(args.fc_dropout)
        self.relu = nn.ReLU()

        

    def forward(self, g, fp=None) -> torch.Tensor:
        g1 = g
        f1 = g.ndata['h']

        f = self.GNN(g1, f1)

        if not self.return_emb:
            h = self.pool(g1, f)
        else:
            h =  f

        if fp is not None:
            h = torch.concat((h, fp), dim=-1)


        h1 = self.relu(self.fc1_graph(h))
        h1 = self.dropout(h1)
        h1 = self.fc2_graph(h1)
        h1 = self.dropout(h1)





        return h1

class FPEncoder(nn.Module):

    def __init__(self, args):
        super().__init__()
        self.mlp = MLP(in_dim=args.fp_size, hidden_dims=args.mlp_dims+[args.final_embedding_dim], final_activation=None, dropout=args.fc_dropout)

    def forward(self, g, fp) -> torch.Tensor:
        return self.mlp(fp)
        

    
