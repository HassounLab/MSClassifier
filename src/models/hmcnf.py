"""HMCN-F classifier head (torch only, so it can be imported without DGL)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class HMCNFHead(nn.Module):
    """
    Hierarchy-aware classifier head for ClassyFire superclass -> class -> subclass.
    
    Mirrors the EPP HMCNF Net architecture adapted to three ClassyFire levels:
    - Global trunk: dense skip network where each layer concatenates previous 
      hidden state with original input
    - Local branches: one per hierarchy level, branching off the corresponding
      global layer - shallower layers feed coarser levels
    - No global output (Pg) needed - ClassyFire has no flat all-labels prediction
    """

    def __init__(self, in_dim, n_superclass, n_class, n_subclass, dropout, h_size,
                 n_intermediate=0):
        super().__init__()

        self.dropout = dropout
        self.h_size = h_size
        self.in_dim = in_dim
        self.n_intermediate = n_intermediate

        # Global trunk (skip connections concatenate input at each layer)
        self.global1 = nn.Linear(in_dim, h_size)
        self.global2 = nn.Linear(h_size + in_dim, h_size)   # cat([Ag1, x])
        self.global3 = nn.Linear(h_size + in_dim, h_size)   # cat([Ag2, x])

        # Local branches, one per level
        # Ag1 (shallowest) -> superclass (coarsest)
        self.local1 = nn.Linear(h_size, h_size)
        self.localOut1 = nn.Linear(h_size, n_superclass)

        # Ag2 -> intermediate (when n_intermediate > 0) or class (standard)
        self.local2 = nn.Linear(h_size, h_size)
        self.localOut2 = nn.Linear(h_size, n_intermediate if n_intermediate > 0 else n_class)

        # Ag3 -> class (when n_intermediate > 0) or subclass (standard)
        self.local3 = nn.Linear(h_size, h_size)
        self.localOut3 = nn.Linear(h_size, n_class if n_intermediate > 0 else n_subclass)

        # Ag4 -> subclass (only when n_intermediate > 0)
        if n_intermediate > 0:
            self.global4 = nn.Linear(h_size + in_dim, h_size)
            self.local4  = nn.Linear(h_size, h_size)
            self.localOut4 = nn.Linear(h_size, n_subclass)
            self.bn4  = nn.BatchNorm1d(h_size)
            self.bnL4 = nn.BatchNorm1d(h_size)

        # BatchNorms: one pair per level (global, local)
        self.bn1  = nn.BatchNorm1d(h_size)
        self.bnL1 = nn.BatchNorm1d(h_size)

        self.bn2  = nn.BatchNorm1d(h_size)
        self.bnL2 = nn.BatchNorm1d(h_size)

        self.bn3  = nn.BatchNorm1d(h_size)
        self.bnL3 = nn.BatchNorm1d(h_size)

    def forward(self, x):
        """
        :param x: input representation [B, in_dim]
        :returns: (sc_logits, cl_logits, sub_logits) - raw logits at each level,
                  sigmoid is NOT applied here so BCE loss can be computed on logits
        """
        training = self.training

        # Level 1: superclass (shallowest global layer)
        Ag1 = F.dropout(self.bn1(F.relu(self.global1(x))),
                        p=self.dropout, training=training)
        Al1 = F.dropout(self.bnL1(F.relu(self.local1(Ag1))),
                        p=self.dropout, training=training)
        sc_logits = self.localOut1(Al1)                      # [B, n_superclass]

        # Level 2: intermediate (when n_intermediate > 0) or class (standard)
        Ag2 = F.dropout(self.bn2(F.relu(self.global2(torch.cat([Ag1, x], dim=1)))),
                        p=self.dropout, training=training)
        Al2 = F.dropout(self.bnL2(F.relu(self.local2(Ag2))),
                        p=self.dropout, training=training)
        logits2 = self.localOut2(Al2)                        # [B, n_intermediate or n_class]

        # Level 3: class (when n_intermediate > 0) or subclass (standard)
        Ag3 = F.dropout(self.bn3(F.relu(self.global3(torch.cat([Ag2, x], dim=1)))),
                        p=self.dropout, training=training)
        Al3 = F.dropout(self.bnL3(F.relu(self.local3(Ag3))),
                        p=self.dropout, training=training)
        logits3 = self.localOut3(Al3)                        # [B, n_class or n_subclass]

        if self.n_intermediate > 0:
            Ag4 = F.dropout(self.bn4(F.relu(self.global4(torch.cat([Ag3, x], dim=1)))),
                            p=self.dropout, training=training)
            Al4 = F.dropout(self.bnL4(F.relu(self.local4(Ag4))),
                            p=self.dropout, training=training)
            sub_logits = self.localOut4(Al4)                 # [B, n_subclass]
            return sc_logits, logits2, logits3, sub_logits   # (sc, int, cl, sub)
        else:
            return sc_logits, logits2, logits3               # (sc, cl, sub)
