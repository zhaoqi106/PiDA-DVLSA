# file  train.py
import sys
sys.path.append('../')

from model.DVLSA import DVLSA
from torch import optim, nn
from tqdm import trange
from utils import k_matrix
import dgl
import networkx as nx
import copy
import torch as th
import torch


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)

def _grad_and_weight_norm(model):
    g2 = 0.0
    w2 = 0.0
    for p in model.parameters():
        if p is None:
            continue
        if p.grad is not None:
            g2 += float(p.grad.data.norm(2).item() ** 2)
        w2 += float(p.data.norm(2).item() ** 2)
    return float(g2 ** 0.5), float(w2 ** 0.5)


def train(data, args, train_samples, test_samples,fold_id):

    model = DVLSA(data, args).to(device)
    optimizer = optim.AdamW(model.parameters(), weight_decay=args.wd, lr=args.lr)
    bce = nn.BCELoss()

    total_p, train_p = _count_params(model)
    print(f"[FOLD {fold_id}] model params: total={total_p:,} trainable={train_p:,}")

    piRNA_np = data['ps']
    disease_np = data['ds']

    pp_matrix = k_matrix(piRNA_np, args.neighbor)
    dd_matrix = k_matrix(disease_np, args.neighbor)

    pp_nx = nx.from_numpy_matrix(pp_matrix)
    dd_nx = nx.from_numpy_matrix(dd_matrix)
    pp_graph = dgl.from_networkx(pp_nx)
    dd_graph = dgl.from_networkx(dd_nx)


    pd_pairs = copy.deepcopy(data['train_pd'])
    pi_idx = th.as_tensor(pd_pairs[:, 0], dtype=th.int64)
    di_idx = th.as_tensor(pd_pairs[:, 1], dtype=th.int64)
    num_pi = piRNA_np.shape[0]
    num_di = disease_np.shape[0]
    pd_graph = dgl.heterograph(
        {
            ('piRNA', 'pi2dis', 'disease'): (pi_idx, di_idx),
            ('disease', 'dis2pi', 'piRNA'): (di_idx, pi_idx),
        },
        num_nodes_dict={'piRNA': num_pi, 'disease': num_di}
    )

    pp_graph = pp_graph.remove_self_loop().add_self_loop().to(device)
    dd_graph = dd_graph.remove_self_loop().add_self_loop().to(device)
    pd_graph = pd_graph.to(device)


    piRNA_th   = th.as_tensor(piRNA_np,   dtype=th.float32, device=device)
    disease_th = th.as_tensor(disease_np, dtype=th.float32, device=device)

    train_idx_th = th.as_tensor(train_samples[:, :2], dtype=th.long,    device=device)
    train_y_th   = th.as_tensor(train_samples[:, 2],  dtype=th.float32, device=device)
    test_idx_th  = th.as_tensor(test_samples[:, :2],  dtype=th.long,    device=device)

    loss_records = []

    epochs = trange(args.epochs, desc=f'train fold {fold_id}')

    for ep in epochs:
        model.train()
        optimizer.zero_grad()

        pred_train, aux_loss = model(pp_graph, dd_graph, pd_graph, piRNA_th, disease_th, train_idx_th)
        main_loss = bce(th.flatten(pred_train), train_y_th)
        aux_value = aux_loss.item() if isinstance(aux_loss, torch.Tensor) else float(aux_loss)
        total_loss = main_loss + aux_loss

        total_loss.backward()

        grad_norm, weight_norm = _grad_and_weight_norm(model)
        lr_now = float(optimizer.param_groups[0]['lr'])
        optimizer.step()

        loss_records.append({
            'epoch': int(ep + 1),
            'main_loss': float(main_loss.item()),
            'aux_loss': float(aux_value),
            'total_loss': float(total_loss.item()),
            'lr': lr_now,
            'grad_norm': grad_norm,
            'weight_norm': weight_norm,
        })

        epochs.set_postfix({
            'main': f'{main_loss.item():.4f}',
            'aux': f'{aux_value:.4f}',
            'total': f'{total_loss.item():.4f}',
            'lr': f'{lr_now:.5f}'
        })


    model.eval()
    with torch.no_grad():
        pred_test,  _ = model(pp_graph, dd_graph, pd_graph, piRNA_th, disease_th, test_idx_th)
        pred_train, _ = model(pp_graph, dd_graph, pd_graph, piRNA_th, disease_th, train_idx_th)

    # scheduler.step()

    return pred_test, pred_train, loss_records
