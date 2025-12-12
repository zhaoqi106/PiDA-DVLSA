# file  model/PGCN_att_zaixiugai_DNN_cache_copy.py
from torch import nn
import torch.nn.functional as F
import torch
import math
from model.graph_transformer import GraphTransformer
import dgl
import dgl.nn.pytorch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DNN_auto1(nn.Module):
    def __init__(self, input_dim, encoding_dim=64):
        super(DNN_auto1, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 350),
            nn.ReLU(),
            nn.Linear(350, 150),
            nn.ReLU(),
            nn.Linear(150, encoding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 150),
            nn.ReLU(),
            nn.Linear(150, 350),
            nn.ReLU(),
            nn.Linear(350, input_dim),
            nn.Tanh()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

class DNN_auto2(nn.Module):
    def __init__(self, input_dim, encoding_dim=64):
        super(DNN_auto2, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoding_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, input_dim),
            nn.ReLU()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

class Multi_Head_Self_ATT(nn.Module):
    def __init__(self,
                 head_num: int,
                 in_channels: int,
                 out_channels: int,
                 attn_drop: float = 0.1,
                 tau: float = 1.5,
                 rezero_init: float = 0.0):
        super().__init__()
        if out_channels % head_num != 0:
            raise ValueError(f"out_channels({out_channels})  head_num({head_num}) ")
        self.heads = head_num
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim_head = out_channels // head_num
        self.tau = tau

        self.ln = nn.LayerNorm(in_channels)

        self.q_lin = nn.Linear(in_channels, out_channels, bias=False)
        self.k_lin = nn.Linear(in_channels, out_channels, bias=False)
        self.v_lin = nn.Linear(in_channels, out_channels, bias=False)

        self.out_align = None
        if out_channels != in_channels:
            self.out_align = nn.Linear(in_channels, out_channels, bias=False)

        self.gamma = nn.Parameter(torch.tensor(rezero_init, dtype=torch.float32))

        self.attn_drop = nn.Dropout(attn_drop)

        nn.init.xavier_uniform_(self.q_lin.weight)
        nn.init.xavier_uniform_(self.k_lin.weight)
        nn.init.xavier_uniform_(self.v_lin.weight)
        if self.out_align is not None:
            nn.init.xavier_uniform_(self.out_align.weight)

        self.last_alpha = None

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        B, C = x1.size(0), x1.size(1)
        assert C == self.in_channels, "The input dimension is inconsistent with in_channels."

        x = torch.stack([x1, x2], dim=1)
        x = self.ln(x)

        base = x.mean(dim=1)

        q = self.q_lin(base)
        k = self.k_lin(x)
        v = self.v_lin(x)

        H, Dh = self.heads, self.dim_head
        q = q.view(B, H, 1, Dh)
        k = k.view(B, 2, H, Dh).permute(0, 2, 3, 1)
        v = v.view(B, 2, H, Dh).permute(0, 2, 1, 3)

        scores = (q @ k) / (math.sqrt(Dh) * self.tau)
        alpha = F.softmax(scores, dim=-1)
        alpha = self.attn_drop(alpha)

        o = alpha @ v
        attn_out = o.permute(0, 2, 1, 3).contiguous().view(B, self.out_channels)

        if self.out_align is not None:
            base = self.out_align(base)

        out = base + self.gamma * (attn_out - base)

        self.last_alpha = alpha.detach().cpu()

        return out

def multiple_operator(a, b):
    return a * b

def rotate_operator(a, b):
    a_re, a_im = a.chunk(2, dim=-1)
    b_re, b_im = b.chunk(2, dim=-1)
    message_re = a_re * b_re - a_im * b_im
    message_im = a_re * b_im + a_im * b_re
    message = torch.cat([message_re, message_im], dim=-1)
    return message

class DVLSA(nn.Module):
    def __init__(self, data, args):
        super().__init__()
        self.args = args
        self.data = data

        self.piRNA_number   = args.piRNA_number
        self.disease_number = args.disease_number
        self.in_feats       = args.in_feats

        self.ae_weight = args.ae_weight
        self.ae_p = DNN_auto1(self.piRNA_number, self.in_feats)
        self.ae_d = DNN_auto2(self.disease_number, self.in_feats)

        self.gt_layers  = args.gt_layers
        self.gt_heads   = args.gt_heads
        self.gt_dropout = args.dropout
        self.gt_p = GraphTransformer(
            device=device, n_layers=self.gt_layers,
            node_dim=self.in_feats, hidden_dim=self.in_feats, out_dim=self.in_feats,
            n_heads=self.gt_heads, dropout=self.gt_dropout
        )
        self.gt_d = GraphTransformer(
            device=device, n_layers=self.gt_layers,
            node_dim=self.in_feats, hidden_dim=self.in_feats, out_dim=self.in_feats,
            n_heads=self.gt_heads, dropout=self.gt_dropout
        )

        self.hgt_out_dim = args.hgt_out_dim
        self.hgt_head    = args.hgt_head
        self.hgt_layer   = args.hgt_layer
        self.dropout     = args.dropout

        self.proj_p2h = nn.Linear(self.in_feats, self.hgt_out_dim, bias=False)
        self.proj_d2h = nn.Linear(self.in_feats, self.hgt_out_dim, bias=False)

        self.proj_h2p_pi = nn.Linear(self.hgt_out_dim, self.in_feats, bias=False)
        self.proj_h2p_di = nn.Linear(self.hgt_out_dim, self.in_feats, bias=False)

        num_ntypes = 2
        num_etypes = 2
        hgt_cell = dgl.nn.pytorch.conv.HGTConv(
            self.hgt_out_dim,
            int(self.hgt_out_dim / self.hgt_head),
            self.hgt_head,
            num_ntypes,
            num_etypes,
            self.dropout * 1.5
        )
        self.hgt = nn.ModuleList([hgt_cell for _ in range(self.hgt_layer)])

        self.fuse_attn_pi = Multi_Head_Self_ATT(self.gt_heads, self.in_feats, self.in_feats)
        self.fuse_attn_di = Multi_Head_Self_ATT(self.gt_heads, self.in_feats, self.in_feats)
        self.fuse_ln_pi = nn.LayerNorm(self.in_feats)
        self.fuse_ln_di = nn.LayerNorm(self.in_feats)
        self.fuse_drop  = nn.Dropout(p=min(0.5, self.dropout + 0.1))

        mlp_in = 2 * self.in_feats
        self.mlp = nn.Sequential()
        in_feat = mlp_in
        for idx, out_feat in enumerate(args.mlp):
            self.mlp.add_module(f'linear_{idx}', nn.Linear(in_feat, out_feat))
            if idx != len(args.mlp) - 1:
                self.mlp.add_module(f'relu_{idx}', nn.ReLU())
                self.mlp.add_module(f'dropout_{idx}', nn.Dropout(p=self.dropout))
            in_feat = out_feat
        self.mlp.add_module('sigmoid', nn.Sigmoid())

        self._alpha = 0.1

        self.cache = dict()


    def forward(self, pp_graph, dd_graph, pd_graph, piRNA, disease, samples):

        z_p, recon_p = self.ae_p(piRNA)
        z_d, recon_d = self.ae_d(disease)
        ae_loss = F.mse_loss(recon_p, piRNA) + F.mse_loss(recon_d, disease)
        p_in, d_in = z_p, z_d


        pp_graph = pp_graph.to(device)
        dd_graph = dd_graph.to(device)
        with pp_graph.local_scope():
            with dd_graph.local_scope():
                pp_graph.ndata['sim_feature'] = p_in
                dd_graph.ndata['sim_feature'] = d_in
                p_layers = self.gt_p(pp_graph)
                d_layers = self.gt_d(dd_graph)
        p_gt = p_layers[-1]
        d_gt = d_layers[-1]
        p_gt = F.relu(self._alpha * p_in + (1 - self._alpha) * p_gt)
        d_gt = F.relu(self._alpha * d_in + (1 - self._alpha) * d_gt)


        g_homo = dgl.to_homogeneous(pd_graph)
        conv_dev = next(self.hgt[0].parameters()).device
        g_homo = g_homo.to(conv_dev)
        feats_md = torch.cat([self.proj_p2h(p_gt), self.proj_d2h(d_gt)], dim=0).to(conv_dev)
        for layer in self.hgt:
            try:
                feats_md = layer(g_homo, feats_md, g_homo.ndata['_TYPE'], g_homo.edata['_TYPE'], presorted=True)
            except TypeError:
                feats_md = layer(g_homo, feats_md, g_homo.ndata['_TYPE'], g_homo.edata['_TYPE'])
        p_hgt = feats_md[:self.piRNA_number, :]
        d_hgt = feats_md[self.piRNA_number:self.piRNA_number + self.disease_number, :]

        p_hgt_aligned = self.proj_h2p_pi(p_hgt)
        d_hgt_aligned = self.proj_h2p_di(d_hgt)

        p_fused = self.fuse_attn_pi(p_gt, p_hgt_aligned)
        d_fused = self.fuse_attn_di(d_gt, d_hgt_aligned)
        p_fused = self.fuse_drop(self.fuse_ln_pi(p_fused))
        d_fused = self.fuse_drop(self.fuse_ln_di(d_fused))

        pi_idx = samples[:, 0].long()
        di_idx = samples[:, 1].long()
        a = p_fused[pi_idx]
        b = d_fused[di_idx]

        mul_feat = multiple_operator(a, b)

        if a.size(1) % 2 != 0:
            a_pad = F.pad(a, (0, 1), mode='constant', value=0.0)
            b_pad = F.pad(b, (0, 1), mode='constant', value=0.0)
            rot_full = rotate_operator(a_pad, b_pad)
            rot_feat = rot_full[:, :a.size(1)]
        else:
            rot_feat = rotate_operator(a, b)

        pair_feat = torch.cat([mul_feat, rot_feat], dim=1)
        pred = self.mlp(pair_feat)

        aux_loss = self.ae_weight * ae_loss
        return pred, aux_loss
