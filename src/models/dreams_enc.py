import torch
import torch.nn as nn
from math import ceil
from src.models.encoders import MLP

from torch.nn import Parameter
import torch.nn.functional as F


# all default constructor values, were the values used in the DreaMS saved checkpoint

class BaseDreaMSTransformer(nn.Module):

    def __init__(self, d_model=1024, n_layers=7, nheads=8, dropout=0.1, vanilla_transformer=False, d_graphormer_dim=0):
        super().__init__()
        
        if vanilla_transformer:
            encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, dim_feedforward=d_model * 4,
                                                       nhead=nheads, activation='gelu', dropout=dropout,
                                                       batch_first=True, norm_first=True)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        else:
            self.transformer_encoder = TransformerEncoder(d_model=d_model, n_layers=n_layers, nheads=nheads, dropout=dropout, d_graphormer_dim=d_graphormer_dim)
        self.d_graphormer_dim = d_graphormer_dim

    def forward(self, spec_tokens, src_mask, graphormer_dists=None):
        return self.transformer_encoder(spec_tokens, src_mask, graphormer_dists)


#TODO: confirm constructor parameters in saved model inspection
# basically runs pos_encoding on mz on input and applies contarstive head
class DreaMS(BaseDreaMSTransformer):
    def __init__(self, d_model=1024, n_layers=7, nheads=8, dropout=0.1, vanilla_transformer=False, d_graphormer_dim=0, d_fourier=980, d_peak=44, fourier_strategy='lin_float_int', fourier_num_freqs=None, min_mz_freq=1.0e-4, max_mz_freq=1000, ff_fourier_depth=5, ff_fourier_d=512, ff_peak_depth=1, graphormer_mz_diffs=True, graphormer_parameterized=False):
        super().__init__(d_model=d_model, n_layers=n_layers, nheads=nheads, dropout=dropout, vanilla_transformer=vanilla_transformer, d_graphormer_dim=d_graphormer_dim)

        self.max_mz = max_mz_freq

        self.graphormer_mz_diffs = graphormer_mz_diffs
        self.graphormer_parameterized = graphormer_parameterized
        
        if d_fourier:
            self.fourier_enc = FourierFeatures(strategy=fourier_strategy, num_freqs=fourier_num_freqs,
                                           x_min=min_mz_freq,
                                           x_max=max_mz_freq,
                                           trainable=False)

            self.ff_fourier = FeedForwardDreaMS(in_dim=self.fourier_enc.num_features(), out_dim=d_fourier, dropout=dropout,
                                      depth=ff_fourier_depth, hidden_dim=ff_fourier_d, bias=True)
        
        token_dim = 2 # use only mz and intensity, no charge
        self.ff_peak = FeedForwardDreaMS(in_dim=token_dim, hidden_dim=d_peak, out_dim=d_peak, depth=ff_peak_depth,
                                   dropout=dropout, bias=True)
        self.head = nn.Linear(d_model, d_model, bias=True)

    def forward(self, spec, n_peaks=None):
        """
        :param spec: obtains mz, intensity pairs with original mz values and intensity scaled 0-1. Each peak is ordered pair of (mz, intensity). For each peak and intensity. Value is -5 for both m/z and intensity for padding peaks
        :type spec: torch.tensor [B_batches x N_num_peaks x 2]
        """
        # get padding matrix
        # get graphormer data
        # run sequence of models
        pad = (spec == -5)
        pad = torch.all(pad, -1)

        peak_embs = self.ff_peak(self._normalize_mz(spec))
        
        fourier_features = self.ff_fourier(self.fourier_enc(spec[..., [0]]))
        spec_reps = torch.cat([peak_embs, fourier_features], dim=-1)

        graphormer_dists = None
        if self.graphormer_mz_diffs:
            graphormer_dists = fourier_features.unsqueeze(2) - fourier_features.unsqueeze(1)

        spec_reps = self.transformer_encoder(spec_reps, pad, graphormer_dists)

        # uses precursor peak to project head an output rep
        spec_rep = spec_reps[:, -1, ...]
        spec_rep = self.head(spec_rep)

        return spec_rep

    def _normalize_mz(self, spec):
        """ normalizes m/z only to scale of 0-1 where 1 corresponds to max_mz
        """
        spec[:, :, 0] = spec[:, :, 0]/self.max_mz
        return spec

    def load_pretrained(self, device, model_ckpt):
        pretrain_path = model_ckpt 
        state_dict = torch.load(pretrain_path, map_location=device)['state_dict']
        self.load_state_dict(state_dict, strict=False)
        
        
        

# replaces tokenization layer with one that uses formulas
class DreaMSFormula(BaseDreaMSTransformer):
    INTENSITY = 1

    def __init__(self, d_model=1024, n_layers=7, nheads=8, dropout=0.1, vanilla_transformer=False, d_graphormer_dim=0, diff_form_dim=64, form_in_dim=12, form_dims=[64], graphormer_form_diffs=True):
        super().__init__(d_model=d_model, n_layers=n_layers, nheads=nheads, dropout=dropout, vanilla_transformer=vanilla_transformer, d_graphormer_dim=d_graphormer_dim)

        form_in_dim += DreaMSFormula.INTENSITY

        
        self.formulaEnc = MLP(in_dim=form_in_dim, hidden_dims=form_dims+[d_model], dropout=dropout)
        self.head = nn.Linear(d_model, d_model, bias=True)

        if graphormer_form_diffs:
            self.formulaProj = torch.nn.Linear(form_in_dim, diff_form_dim)

        self.graphormer_form_diffs = graphormer_form_diffs


    # uses formula head to project, then use pairwise diffs
    def forward(self, spec, n_peaks=None):
        pad = (spec == -5)
        pad = torch.all(pad, -1)

        spec_reps = self.formulaEnc(spec)

        if self.graphormer_form_diffs:
            form_reps = self.formulaProj(spec)
            graphormer_dists = form_reps.unsqueeze(2) - form_reps.unsqueeze(1)
        
        spec_reps = self.transformer_encoder(spec_reps, pad, graphormer_dists)

        # uses precursor peak to project head an output rep
        spec_rep = spec_reps[:, -1, ...]
        spec_rep = self.head(spec_rep)

        return spec_rep

    def load_pretrained(self, device, model_ckpt):
        pretrain_path = model_ckpt 
    def load_pretrained(self, device, model_ckpt):
        pretrain_path = model_ckpt
        state_dict = torch.load(pretrain_path, map_location=device)['state_dict']
        self.load_state_dict(state_dict, strict=False)

class FeedForwardDreaMS(nn.Module):

    def __init__(self, in_dim, out_dim, hidden_dim, depth=None, act_last=True, act=nn.ReLU, bias=True, dropout=0):
        super().__init__()

        if isinstance(hidden_dim, int):
            assert depth is not None
            hidden_dim = [hidden_dim] * depth
        elif hidden_dim == 'interpolated':
            assert depth is not None
            hidden_dim = utils.interpolate_interval(a=in_dim, b=out_dim, n=depth - 1, only_inter=True, rounded=True)
        elif isinstance(hidden_dim, Sequence):  # e.g. is List or Tuple
            depth = len(hidden_dim)
        else:
            raise ValueError

        self.ff = nn.ModuleList([])
        for l in range(depth):
            d1 = hidden_dim[l - 1] if l != 0 else in_dim
            d2 = hidden_dim[l] if l != depth - 1 else out_dim
            self.ff.append(nn.Linear(d1, d2, bias=bias))
            if l != depth - 1:
                self.ff.append(nn.Dropout(p=dropout))
            if l != depth - 1 or act_last:
                self.ff.append(act())
        self.ff = nn.Sequential(*self.ff)

    def forward(self, x):
        return self.ff(x)

class TransformerEncoder(nn.Module):
    """Self-attention Transformer Encoder"""
    def __init__(self, d_model=1024, n_layers=7, nheads=8, dropout=0.1, pre_norm=True, use_scale_norm=False, d_graphormer_dim=0):
        super(TransformerEncoder, self).__init__()
        self.residual_dropout = dropout
        self.n_layers = n_layers
        self.pre_norm = pre_norm

        self.atts = nn.ModuleList([MultiheadAttention(d_model=d_model, nheads=nheads, attn_dropout=dropout, d_graphormer_dim=d_graphormer_dim) for _ in range(self.n_layers)])
        self.ffs = nn.ModuleList([FeedForward(d_model=d_model, ff_dropout=dropout) for _ in range(self.n_layers)])

        num_scales = self.n_layers * 2 + 1 if self.pre_norm else self.n_layers * 2
        if use_scale_norm:
            self.scales = nn.ModuleList([ScaleNorm(d_model ** 0.5) for _ in range(num_scales)])
        else:
            self.scales = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_scales)])

    def forward(self, src_inputs, src_mask, graphormer_dists=None):
        """ Applies a droput -> Transformer Layer -> Transformer_layer -> ... -> ScaleNorm (if pre_norm)
        Transformer layer: X-> Block1 -> Block2. Pre_norm applies ScaleNorm at start of block and post_norm applies ScaleNorm at end of block
        Block1: multihead attention -> Dropout -> Residual
        Block2: Feedforward -> Dropout -> Residual 
        """
        pre_norm = self.pre_norm
        post_norm = not pre_norm

        x = F.dropout(src_inputs, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            att = self.atts[i]
            ff = self.ffs[i]
            att_scale = self.scales[2 * i]
            ff_scale = self.scales[2 * i + 1]

            residual = x
            x = att_scale(x) if pre_norm else x
            x, _ = att(q=x, k=x, v=x, mask=src_mask, graphormer_dists=graphormer_dists)
            x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
            x = att_scale(x) if post_norm else x

            residual = x
            x = ff_scale(x) if pre_norm else x
            x = ff(x)
            x = residual + F.dropout(x, p=self.residual_dropout, training=self.training)
            x = ff_scale(x) if post_norm else x

        x = self.scales[-1](x) if pre_norm else x
        return x

class ScaleNorm(nn.Module):
    """ScaleNorm, scales input rep by a learnable scalar factor normalized by the representation magnitude"""
    def __init__(self, scale, eps=1e-5):
        super(ScaleNorm, self).__init__()
        self.scale = Parameter(torch.tensor(scale))
        self.eps = eps

    def forward(self, x):
        norm = self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps)
        return x * norm

class MultiheadAttention(nn.Module):
    """
    MultiheadAttention module
    I learned a lot from https://github.com/pytorch/fairseq/blob/master/fairseq/modules/multihead_attention.py


    :param attn_mechanism:
    :type attn_mechanism: str {'dot-product', 'additive_v'}
    :param d_graphormer_dim: specifies input size of linear layer to ...???, when 0, graphormer layer is not used
    :type d_graphormer_dim: int
    """
    def __init__(self, d_model=1024, nheads=8, attn_dropout=0.1, use_transformer_bias=False, attn_mechanism='dot_product', d_graphormer_dim=0):
        super(MultiheadAttention, self).__init__()

        self.d_model = d_model
        self.nheads = nheads
        self.dropout = attn_dropout
        self.use_transformer_bias = use_transformer_bias
        self.attn_mechanism = attn_mechanism
        self.d_graphormer_dim = d_graphormer_dim

        if self.d_model % self.nheads != 0:
            raise ValueError('Required: d_model % nheads == 0.')

        self.head_dim = self.d_model // self.nheads
        self.scale = self.head_dim ** -0.5

        # Parameters for linear projections of queries, keys, values and output
        self.weights = Parameter(torch.Tensor(4 * self.d_model, self.d_model))
        if self.use_transformer_bias:
            self.biases = Parameter(torch.Tensor(4 * self.d_model))

        if self.d_graphormer_dim:
            self.lin_graphormer = nn.Linear(self.d_graphormer_dim, self.nheads, bias=False)

        # initializing
        # If we do Xavier normal initialization, std = sqrt(2/(2D))
        # but it's too big and causes unstability in PostNorm
        # so we use the smaller std of feedforward module, i.e. sqrt(2/(5D))
        mean = 0
        std = (2 / (5 * self.d_model)) ** 0.5
        nn.init.normal_(self.weights, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.biases, 0.)

        if self.attn_mechanism == 'additive_v':
            self.additive_v = Parameter(torch.Tensor(self.nheads, self.head_dim))
            nn.init.normal_(self.additive_v, mean=mean, std=std)

    def forward(self, q, k, v, mask, graphormer_dists=None, do_proj_qkv=True):
        """ Applies attention by first creating attention weights with softmax, followed by dropout and attending on values finally an output projection head is used.

        Additionally graphormer_dists are used to capture m/z offsets between all pairs of peaks as a dense graph as a reprsentation. Representation of diffs are projected into a scalar for each head which is added as a bias into a the attn weight matrix  prior to softmax. When no projection for grapher_dists is used, instead each, dims are summed to produce the same bias value that is added into each head

        Finally 3 attention mechanisms are considered for creating the attention weight matrix:
        
        1) dot_product: attention is calculated as dot-product of each pair of query and key vectors
        2) additive_fixed : attention is calculated as difference between each pair of query and key vectors then summed across the dims. Essentially for a pair it gets the total difference of a vector pair (L1 norm of diff vector)
        3) additive_v : attention is calculated as difference between each pair of query and key vector element-wise multipled by a learned value vector then summed across the dims. Esentially for a pair it gets the total difference of a vector pair weighted by learned weights to prioritize difference of some dimensions over others

        
        TODO: document shapes.

        :param q:
        :param k:
        :param v:
        :param mask:
        :param do_proj_qkv:
        :return:
        """
        bs, n, d = q.size()


        if do_proj_qkv:
            q, k, v = self.proj_qkv(q, k, v)

        q = self._split_heads(q)
        k = self._split_heads(k)
        v = self._split_heads(v)

        if self.attn_mechanism == 'dot_product': # dot-prod of each query key pair
            att_weights = torch.einsum('bhnd,bhdm->bhnm', q, k.transpose(-2, -1))
        elif self.attn_mechanism == 'additive_v' or self.attn_mechanism == 'additive_fixed': # diff of query-key pair, then summed over dim of reps, to get attn weight
            att_weights = (q.unsqueeze(-2) - k.unsqueeze(-3))
            if self.attn_mechanism == 'additive_v': # diff of query-key pair, multiplied over a single learned value vector
                att_weights = (att_weights * self.additive_v.unsqueeze(0).unsqueeze(2).unsqueeze(3))
            att_weights = att_weights.sum(dim=-1)
        else:
            raise NotImplementedError(f'"{self.attn_mechanism}" attention mechanism is not implemented.')
        att_weights = att_weights * self.scale

        if graphormer_dists is not None:
            if self.d_graphormer_dim:
                # (bs, n, n, dists_d) -> (bs, n, n, nheads) -> (bs, nheads, n, n) = A.shape
                att_bias = self.lin_graphormer(graphormer_dists).permute(0, 3, 1, 2)
            else:
                # (bs, n, n, dists_d) -> (bs, 1, n, n) broadcastable with A
                att_bias = graphormer_dists.sum(dim=-1).unsqueeze(1)
            att_weights = att_weights + att_bias

        if mask is not None:
            att_weights.masked_fill_(mask.unsqueeze(1).unsqueeze(-1), -1e9)

        att_weights = F.softmax(att_weights, dim=-1)
        att_weights = F.dropout(att_weights, p=self.dropout, training=self.training)
        _att_weights = att_weights.reshape(-1, n, n)
        output = torch.bmm(_att_weights, v.reshape(bs * self.nheads, -1, self.head_dim))
        output = output.reshape(bs, self.nheads, n, self.head_dim).transpose(1, 2).reshape(bs, n, -1)
        output = self.proj_o(output)

        return output, att_weights

    def _split_heads(self, tokens):
        """ Splits the represenetation of each token into a partition of n_head representations for each token

        :param tokens: representation of each token to split into seperate heads 
        :type tokens: torch.tensor [B_batch_size x L_num_tokens x d_model]

        :return: **token_heads** - representation of each head of each token by splitting representation into N_num_heads
        :rtype: torch.tensor [B_batch_size x L_num_tokens x N_num_heads x Dh_head_dim]
        """
        B_batch_size, L_num_tokens, d_model = tokens.size()
        return tokens.reshape(B_batch_size, L_num_tokens, self.nheads, self.head_dim).transpose(1, 2)

    def proj_qkv(self, q, k, v):
        """ Applies projection on query, key and value using a linear transform.
        """
        qkv_same = q.data_ptr() == k.data_ptr() == v.data_ptr()
        kv_same = k.data_ptr() == v.data_ptr()

        if qkv_same: # applies seperate projection head Q,K,V on same input rep
            q, k, v = self._proj(q, end=3 * self.d_model).chunk(3, dim=-1)
        elif kv_same: # applies Q projection head on Q data, and K,V projection head on shared K,V input rep
            q = self._proj(q, end=self.d_model)
            k, v = self._proj(k, start=self.d_model, end=3 * self.d_model).chunk(2, dim=-1)
        else: # applies Q,K,V projection head on each input rep Q,K,V
            q = self.proj_q(q)
            k = self.proj_k(k)
            v = self.proj_v(v)

        return q, k, v

    def _proj(self, x, start=0, end=None):
        """ Applies linear projection using learned weights. Learned weights is a concatenation of weights for query, key, value and output, so strat/end specifies indicies for weights belonging to which projection
        """
        weight = self.weights[start:end, :]
        bias = None if not self.use_transformer_bias else self.biases[start:end]
        return F.linear(x, weight=weight, bias=bias)

    def proj_q(self, q):
        return self._proj(q, end=self.d_model)

    def proj_k(self, k):
        return self._proj(k, start=self.d_model, end=2 * self.d_model)

    def proj_v(self, v):
        return self._proj(v, start=2 * self.d_model, end=3 * self.d_model)

    def proj_o(self, x):
        return self._proj(x, start=3 * self.d_model)
        
class FeedForward(nn.Module):
    """FeedForward, projects embedding of dim d_model up to a feedforward dim using a 1 Layer MLP then a linear projection back into dimension d_model. Feedforward dim is just d_model*4 """
    def __init__(self, d_model=1024, ff_dropout=0.1, use_transformer_bias=False):
        super(FeedForward, self).__init__()
        self.dropout = ff_dropout
        self.d_model = d_model
        self.ff_dim = 4 * d_model
        self.use_transformer_bias = use_transformer_bias

        self.in_proj = nn.Linear(self.d_model, self.ff_dim, bias=self.use_transformer_bias)
        self.out_proj = nn.Linear(self.ff_dim, self.d_model, bias=self.use_transformer_bias)

        # initializing
        mean = 0
        std = (2 / (self.ff_dim + self.d_model)) ** 0.5
        nn.init.normal_(self.in_proj.weight, mean=mean, std=std)
        nn.init.normal_(self.out_proj.weight, mean=mean, std=std)
        if self.use_transformer_bias:
            nn.init.constant_(self.in_proj.bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)

    def forward(self, x):
        """

        d_model -(MLP + dropout) -> ff_dim -(lin)-> d_model 
        """
        # my preliminary experiments show all RELU-variants
        # work the same and slower, RELU FTW!!!
        y = F.relu(self.in_proj(x))
        y = F.dropout(y, p=self.dropout, training=self.training)
        return self.out_proj(y)

class FourierFeatures(nn.Module):
    def __init__(self, strategy='lin_float_int', x_min=1.0e-4, x_max=1000, trainable=False, funcs='both', sigma=10, num_freqs=None):

        assert strategy in {'random', 'voronov_et_al', 'lin_float_int'}
        assert funcs in {'both', 'sin', 'cos'}
        assert x_min < 1

        super().__init__()
        self.funcs = funcs
        self.strategy = strategy
        self.trainable = trainable
        self.num_freqs = num_freqs

        if strategy == 'random':
            self.b = torch.randn(num_freqs) * sigma
        if self.strategy == 'voronov_et_al':
            self.b = torch.tensor(
                [1 / (x_min * (x_max / x_min) ** (2 * i / (num_freqs - 2))) for i in range(1, num_freqs)],
            )
        elif self.strategy == 'lin_float_int':
            self.b = torch.tensor(
                [1 / (x_min * i) for i in range(2, ceil(1 / x_min), 2)] +
                [1 / (1 * i) for i in range(2, ceil(x_max), 1)],
            )
        self.b = self.b.unsqueeze(0)

        self.b = nn.Parameter(self.b, requires_grad=self.trainable)
        self.register_parameter('Fourier frequencies', self.b)

    def forward(self, x):
        x = 2 * torch.pi * x @ self.b
        if self.funcs == 'both':
            x = torch.cat((torch.cos(x), torch.sin(x)), dim=-1)
        elif self.funcs == 'cos':
            x = torch.cos(x)
        elif self.funcs == 'sin':
            x = torch.sin(x)
        return x

    def num_features(self):
        return self.b.shape[1] if self.funcs != 'both' else 2 * self.b.shape[1]
