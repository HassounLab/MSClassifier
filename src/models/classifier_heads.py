import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dglnn
import numpy as np
import pickle
import json

from src.utils.eval import get_ontology_dict


def build_classyfire_graph(chem_ont_pth, valid_sc_names, valid_cl_names, valid_sub_names):
    '''
    Builds a DGL graph of the ClassyFire hierarchy for tiers 2, 3, 4.

    Nodes are ordered: [superclass nodes + class nodes + subclass nodes]
    matching the order all_class_names is built in ClassyFireTransform.

    Returns:
        g             - DGL graph with edges parent -> child
        node_to_idx   - dict mapping class name to node index
        tier_masks    - dict with boolean masks for each tier
                        {'superclass': tensor, 'class': tensor, 'subclass': tensor}
    '''
    ontology_dict, ontology_dict_by_id, tier_to_id = get_ontology_dict(chem_ont_pth)

    # Name -> id lookup
    name_to_id = {data['name']: ont_id for ont_id, data in ontology_dict_by_id.items()}

    # All valid nodes are in order: sc, cl, sub
    all_names = list(valid_sc_names) + list(valid_cl_names) + list(valid_sub_names)
    node_to_idx = {name: i for i, name in enumerate(all_names)}
    n_nodes = len(all_names)

    # Build edge list
    src_nodes = []
    dst_nodes = []

    for name in all_names:
        if name not in name_to_id:
            continue
        ont_id = name_to_id[name]
        parent_id = ontology_dict_by_id[ont_id].get('is_a', None)
        if parent_id is None:
            continue
        if parent_id not in ontology_dict_by_id:
            continue
        parent_name = ontology_dict_by_id[parent_id]['name']
        if parent_name in node_to_idx and name in node_to_idx:
            src_nodes.append(node_to_idx[parent_name])  # edge start
            dst_nodes.append(node_to_idx[name])         # edge end

    g = dgl.graph((src_nodes, dst_nodes), num_nodes=n_nodes)
    g = dgl.add_self_loop (g)

    # Tier masks to extract output logits
    n_sc = len(valid_sc_names)
    n_cl = len(valid_cl_names)
    n_sub = len(valid_sub_names)

    tier_masks = {
        'superclass': (0, n_sc),
        'class': (n_sc, n_sc + n_cl),
        'subclass': (n_sc + n_cl, n_sc + n_cl + n_sub)
    }

    return g, node_to_idx, tier_masks


def build_node_features(node_to_idx, all_names, class_rep_dict, embedding_dim):
    '''
    Builds initial node featue matrix. Initialize using mean fingerprint embbedding
    when available. Fallback to random initialiization.

    Returns:
        init_feats  - [n_nodes, embedding_dim] float tensor
        n_random    - number of nodes that fell back to random init
        n_fp        - number of nodes initialized from fingerprints  
    '''
    from sklearn.decomposition import PCA
    import numpy as np

    n_nodes = len(node_to_idx)
    init_feats = torch.zeros(n_nodes, embedding_dim)

    if class_rep_dict is None:
        for name, idx in node_to_idx.items():
            nn.init.xavier_uniform_(init_feats[idx].unsqueeze(0))
        return init_feats, n_nodes, 0

    # Determine fp_dim from first available entry
    sample_fp = next(iter(class_rep_dict.values()))
    fp_dim = len(sample_fp)

    # Fit PCA only on nodes that have fingerprint data
    fp_names = [name for name in node_to_idx if name in class_rep_dict]
    fp_matrix = np.stack([class_rep_dict[name] for name in fp_names])  # [n_fp, fp_dim]

    if fp_dim > embedding_dim:
        pca = PCA(n_components=embedding_dim)
        pca.fit(fp_matrix)
        transform = lambda fp: pca.transform(fp.reshape(1, -1))[0]
    else:
        # fp_dim <= embedding_dim, pad if needed
        transform = lambda fp: np.pad(fp, (0, embedding_dim - fp_dim))


    fp_dim = None
    if class_rep_dict is not None:
        sample_fp = next(iter(class_rep_dict.values()))
        fp_dim = len(sample_fp)

    n_fp = 0
    n_random = 0
    for name, idx in node_to_idx.items():
        if name in class_rep_dict:
            projected = transform(class_rep_dict[name])
            init_feats[idx] = torch.tensor(projected, dtype=torch.float32)
            n_fp += 1
        else:
            nn.init.xavier_uniform_(init_feats[idx].unsqueeze(0))
            n_random += 1

    return init_feats, n_random, n_fp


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
    

class _GATHeadBase(nn.Module):
    '''
    Share initilization logic for both GAT variants

    node feature dimension = embedding_dim + in_dim
    (class ebedding concatenated with spectrum representation z)
    '''

    def __init__(
            self, in_dim,
            n_superclass, n_class, n_subclass,
            valid_sc_names, valid_cl_names, valid_sub_names,
            chem_ont_pth, embedding_dim, n_heads, dropout,
            class_rep_dict=None
    ):
        super().__init__()

        self.in_dim = in_dim
        self.embedding_dim = embedding_dim
        self.n_heads = n_heads
        self.dropout = dropout

        # Build graph
        g, node_to_idx, tier_masks = build_classyfire_graph(
            chem_ont_pth, valid_sc_names, valid_cl_names, valid_sub_names
        )

        self.register_buffer('_graph_src', g.edges()[0])
        self.register_buffer('_graph_dst', g.edges()[1])
        self._n_nodes = g.num_nodes()
        self.tier_masks = tier_masks
        self.node_to_idx = node_to_idx

        # Node embeddings
        init_feats, n_random, n_fp = build_node_features(
            node_to_idx,
            list(valid_sc_names) + list(valid_cl_names) + list(valid_sub_names),
            class_rep_dict,
            embedding_dim
        )
        print(f"GAT node embeddings: {n_fp} fingerprint-initialized, {n_random} random-initialized")

        # Node embedding matrix
        self.node_embeddings = nn.Parameter(init_feats)

        # Node feature dim post-concat with z
        self.node_feat_dim = embedding_dim + in_dim

        # Input projection: [node_emb, z] -> GAT input dim
        self.input_proj = nn.Linear(self.node_feat_dim, embedding_dim)

        # Output projection: one vector per tier
        gat_out_dim = embedding_dim * n_heads
        readout_dim = gat_out_dim + in_dim   # re-inject z at readout
        self.out_sc = nn.Linear(readout_dim, 1)
        self.out_cl = nn.Linear(readout_dim, 1)
        self.out_sub = nn.Linear(readout_dim, 1)

        self.norm = nn.LayerNorm(embedding_dim)
        self.dropout_layer = nn.Dropout(dropout)

    def _get_graph(self, device):
        """Reconstruct DGL graph on the device"""
        return dgl.graph(
            (self._graph_src, self._graph_dst),
            num_nodes=self._n_nodes
        ).to(device)
    
    def _init_node_feats(self, z):
        """
        Build per-spectrum node feature matrix.

        z: [B, in_dim]
        returns: [B, n_nodes, embedding_dim] after input projection
        """
        B = z.shape[0]
        n = self._n_nodes

        # node_embeddings: [n_nodes, embedding_dim]
        # Expand to batch: [B, n_nodes, embedding_dim]
        node_emb = self.node_embeddings.unsqueeze(0).expand(B, -1, -1)

        # z: [B, in_dim] -> [B, 1, in_dim] -> [B, n_nodes, in_dim]
        z_expanded = z.unsqueeze(1).expand(-1, n, -1)

        # Concatenate: [B, n_nodes, embedding_dim + in_dim]
        h = torch.cat([node_emb, z_expanded], dim=-1)

        # Project to embedding_dim: [B, n_nodes, embedding_dim]
        h = F.relu(self.input_proj(h))
        h = self.norm(h)

        return h
    
    def _extract_logits(self, node_out, z):
        B, n_nodes, _ = node_out.shape
        z_expanded = z.unsqueeze(1).expand(-1, n_nodes, -1)
        node_out = torch.cat([node_out, z_expanded], dim=-1)

        sc_start, sc_end = self.tier_masks['superclass']
        cl_start, cl_end = self.tier_masks['class']
        sub_start, sub_end = self.tier_masks['subclass']

        sc_logits  = self.out_sc( node_out[:, sc_start:sc_end, :]).squeeze(-1)
        cl_logits  = self.out_cl( node_out[:, cl_start:cl_end, :]).squeeze(-1)
        sub_logits = self.out_sub(node_out[:, sub_start:sub_end, :]).squeeze(-1)

        return sc_logits, cl_logits, sub_logits


class _BatchedGATConv(nn.Module):
    """
    Wraps DGL GATConv to handle batched node features [B, n_nodes, feat_dim].
    DGL GATConv expects [n_nodes, feat_dim] so we loop over batch or reshape.
    Uses reshape trick: treat B*n_nodes as a larger graph with B disconnected
    copies, then reshape output back
    """

    def __init__(self, in_feats, out_feats, num_heads, dropout, residual=True):
        super().__init__()
        self.gat = dglnn.GATConv(
            in_feats=in_feats,
            out_feats=out_feats,
            num_heads=num_heads,
            feat_drop=dropout,
            attn_drop=dropout,
            residual=residual,
            activation=F.elu,
        )
        self.num_heads = num_heads
        self.out_feats = out_feats

    def forward(self, g, h):
        """
        g: DGL graph [n_nodes]
        h: [B, n_nodes, in_feats]
        returns: [B, n_nodes, num_heads * out_feats]
        """
        B, n_nodes, feat_dim = h.shape

        # Batch the graph B times
        graphs = [g] * B
        batched_g = dgl.batch(graphs)

        # Flatten node features: [B * n_nodes, feat_dim]
        h_flat = h.reshape(B * n_nodes, feat_dim)

        # Run GAT
        out_flat = self.gat(batched_g, h_flat)
        # out_flat: [B * n_nodes, num_heads, out_feats]

        # Flatten heads: [B * n_nodes, num_heads * out_feats]
        out_flat = out_flat.reshape(B * n_nodes, self.num_heads * self.out_feats)

        # Restore batch dim: [B, n_nodes, num_heads * out_feats]
        out = out_flat.reshape(B, n_nodes, self.num_heads * self.out_feats)

        return out


class GATHeadTopDown(_GATHeadBase):
    """
    GAT classifier head with top-down message passing

    Information flows superclass -> class -> subclass.
    One GAT layer covers the full hierarchy in a single pass
    since the tree is only 2 hops deep

    Forward pass:
        1. Initialize node features from [class_embedding, z]
        2. Top-down GAT pass - parent nodes inform child nodes
        3. Extract logits per tier from updated node representations
    """

    def __init__(self, in_dim, n_superclass, n_class, n_subclass,
                 valid_sc_names, valid_cl_names, valid_sub_names,
                 chem_ont_pth, embedding_dim, n_heads, dropout,
                 class_rep_dict=None):
        super().__init__(
            in_dim, n_superclass, n_class, n_subclass,
            valid_sc_names, valid_cl_names, valid_sub_names,
            chem_ont_pth, embedding_dim, n_heads, dropout, class_rep_dict
        )

        # Single top-down GAT layer
        # Graph edges are parent->child so messages flow top-down naturally
        self.gat_td = _BatchedGATConv(
            in_feats=embedding_dim,
            out_feats=embedding_dim,
            num_heads=n_heads,
            dropout=dropout,
            residual=True,
        )

    def forward(self, z):
        """
        z: [B, in_dim]
        returns: sc_logits, cl_logits, sub_logits
        """
        device = z.device
        g = self._get_graph(device)

        # Initialize node features
        h = self._init_node_feats(z)          # [B, n_nodes, embedding_dim]

        # Top-down message passing
        # Edges go parent -> child so GAT naturally propagates superclass -> subclass
        h = self.gat_td(g, h)                 # [B, n_nodes, n_heads * embedding_dim]
        h = self.dropout_layer(h)

        # Extract logits per tier
        return self._extract_logits(h, z)   

class GATHeadBidirectional(_GATHeadBase):
    """
    GAT classifier head with bidirectional message passing.

    Round 1 (bottom-up):  subclass -> class -> superclass
        Fine-grained evidence aggregates upward
    Round 2 (top-down):   superclass -> class -> subclass
        Coarse context propagates downward

    Two separate GAT layers with different weight matrices -
    bottom-up and top-down capture different relationship types.
    """

    def __init__(self, in_dim, n_superclass, n_class, n_subclass,
                 valid_sc_names, valid_cl_names, valid_sub_names,
                 chem_ont_pth, embedding_dim, n_heads, dropout,
                 class_rep_dict=None):
        super().__init__(
            in_dim, n_superclass, n_class, n_subclass,
            valid_sc_names, valid_cl_names, valid_sub_names,
            chem_ont_pth, embedding_dim, n_heads, dropout, class_rep_dict
        )

        gat_out_dim = embedding_dim * n_heads

        # Bottom-up GAT - uses reversed graph (child -> parent edges)
        self.gat_bu = _BatchedGATConv(
            in_feats=embedding_dim,
            out_feats=embedding_dim,
            num_heads=n_heads,
            dropout=dropout,
            residual=True,
        )

        # Top-down GAT - uses original graph (parent -> child edges)
        # Input dim is gat_out_dim since it receives output of bottom-up pass
        self.gat_td = _BatchedGATConv(
            in_feats=gat_out_dim,
            out_feats=embedding_dim,
            num_heads=n_heads,
            dropout=dropout,
            residual=False,  # no residual here since dims change
        )

        # Update output projections to match final gat_out_dim
        final_out_dim = embedding_dim * n_heads
        self.out_sc  = nn.Linear(final_out_dim, 1)
        self.out_cl  = nn.Linear(final_out_dim, 1)
        self.out_sub = nn.Linear(final_out_dim, 1)

    def forward(self, z):
        """
        z: [B, in_dim]
        returns: sc_logits, cl_logits, sub_logits
        """
        device = z.device
        g = self._get_graph(device)
        g_rev = dgl.reverse(g, copy_ndata=False, copy_edata=False)

        # Initialize node features
        h = self._init_node_feats(z)          # [B, n_nodes, embedding_dim]

        # Bottom-up pass (child -> parent)
        h_bu = self.gat_bu(g_rev, h)          # [B, n_nodes, n_heads * embedding_dim]
        h_bu = self.dropout_layer(h_bu)

        # Top-down pass (parent -> child)
        h_td = self.gat_td(g, h_bu)           # [B, n_nodes, n_heads * embedding_dim]
        h_td = self.dropout_layer(h_td)

        # Extract logits per tier
        sc_logits, cl_logits, sub_logits = self._extract_logits(h_td)

        return sc_logits, cl_logits, sub_logits


def get_classifier_head(head_type, params, n_superclass, n_class, n_subclass,
                        valid_sc_names, valid_cl_names, valid_sub_names,
                        class_rep_dict=None):
    """
    Factory function - selects classifier head from config head_type.

    head_type options:
        'hmcnf'         - HMCNFHead (dense skip trunk)
        'chmcnn'        - CHMCNNHead (flat MLP + MCM coherence constraint)
        'gat_topdown'   - GATHeadTopDown
        'gat_bidir'     - GATHeadBidirectional
    """
    import pickle
    in_dim = params['final_embedding_dim']

    if head_type == 'chmcnn':
        with open(params['descendant_mask_pth'], 'rb') as _f:
            _mask_data = pickle.load(_f)
        return CHMCNNHead(
            in_dim=in_dim,
            n_superclass=n_superclass,
            n_class=n_class,
            n_subclass=n_subclass,
            dropout=params['hmcnf_dropout'],
            h_size=params['hmcnf_h_size'],
            descendant_mask=_mask_data['mask'],
        )

    elif head_type == 'hmcnf':
        return HMCNFHead(
            in_dim=in_dim,
            n_superclass=n_superclass,
            n_class=n_class,
            n_subclass=n_subclass,
            dropout=params['hmcnf_dropout'],
            h_size=params['hmcnf_h_size'],
            n_intermediate=params.get('n_intermediate', 0),
        )

    elif head_type in ('gat_topdown', 'gat_bidir'):
        gat_kwargs = dict(
            in_dim=in_dim,
            n_superclass=n_superclass,
            n_class=n_class,
            n_subclass=n_subclass,
            valid_sc_names=valid_sc_names,
            valid_cl_names=valid_cl_names,
            valid_sub_names=valid_sub_names,
            chem_ont_pth=params['chem_ont_pth'],
            embedding_dim=params['gat_head_embedding_dim'],
            n_heads=params['gat_head_n_heads'],
            dropout=params['gat_head_dropout'],
            class_rep_dict=class_rep_dict,
        )
        if head_type == 'gat_topdown':
            return GATHeadTopDown(**gat_kwargs)
        else:
            return GATHeadBidirectional(**gat_kwargs)

    else:
        raise Exception(f"Unknown head_type: {head_type}. "
                        f"Choose from 'hmcnf', 'gat_topdown', 'gat_bidir'.")



class CHMCNNHead(nn.Module):
    """
    C-HMCNN(h) classifier head: flat MLP + Max Constraint Module (MCM).

    h produces raw sigmoid scores for all nodes (superclass + class + subclass).
    MCM sets each node's output score = max over its descendants' h scores,
    guaranteeing hierarchy coherence by construction at inference.

    Reference: Giunchiglia & Lukasiewicz, NeurIPS 2020.
    """

    def __init__(self, in_dim, n_superclass, n_class, n_subclass,
                 dropout, h_size, descendant_mask):
        super().__init__()

        self.dropout   = dropout
        self.n_sc      = n_superclass
        self.n_cl      = n_class
        self.n_sub     = n_subclass
        n_total        = n_superclass + n_class + n_subclass

        # Flat MLP — no tier structure, one output per node across all tiers
        self.fc1 = nn.Linear(in_dim, h_size)
        self.bn1 = nn.BatchNorm1d(h_size)
        self.fc2 = nn.Linear(h_size, h_size)
        self.bn2 = nn.BatchNorm1d(h_size)
        self.out = nn.Linear(h_size, n_total)

        # M[i, j] = 1 if j is a descendant of i (including i itself)
        # Registered as buffer so it moves with .to(device) automatically
        self.register_buffer('M', descendant_mask.float())   # [n_total, n_total]

    def forward(self, x):
        """
        x: [B, in_dim]
        returns: (sc_mcm, cl_mcm, sub_mcm, h_scores)
            sc_mcm, cl_mcm, sub_mcm  - MCM outputs per tier, for eval / MCLoss negative term
            h_scores                  - raw sigmoid outputs of h, for MCLoss positive term
        """
        training = self.training

        h = F.dropout(self.bn1(F.relu(self.fc1(x))),
                      p=self.dropout, training=training)
        h = F.dropout(self.bn2(F.relu(self.fc2(h))),
                      p=self.dropout, training=training)
        h_scores = torch.sigmoid(self.out(h))               # [B, n_total]

        # MCM: score_i = max over descendants j of h_scores_j
        # M: [n_total, n_total], h_scores: [B, n_total]
        # broadcast: [1, n_total, n_total] * [B, 1, n_total] -> [B, n_total, n_total]
        mcm = (self.M.unsqueeze(0) * h_scores.unsqueeze(1)).max(dim=2).values  # [B, n_total]

        sc_mcm  = mcm[:,  :self.n_sc]
        cl_mcm  = mcm[:,  self.n_sc:self.n_sc + self.n_cl]
        sub_mcm = mcm[:,  self.n_sc + self.n_cl:]

        return sc_mcm, cl_mcm, sub_mcm, h_scores
