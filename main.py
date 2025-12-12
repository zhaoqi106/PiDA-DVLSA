# file  main.py
import warnings
warnings.filterwarnings("ignore")
import argparse
import os
import random
import numpy as np
from sklearn.model_selection import KFold
from sklearn import metrics
from typing import List, Tuple
import torch
from utils import get_data, data_processing, make_adj, get_gaussian
from train import train

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def compute_gip(adj_matrix: np.ndarray) -> np.ndarray:
    return get_gaussian(adj_matrix)

def _mean_std(x: List[float]) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std())

def result(args):
    set_seed(args.random_seed)

    data = get_data(args)
    pf = data['pf']
    dss = data['dss']

    args.piRNA_number = data['piRNA_number']
    args.disease_number = data['disease_number']

    data_processing(data, args)
    samples1 = data['train_samples1']
    samples0 = data['train_samples0']

    kf = KFold(n_splits=int(args.kfolds), shuffle=True, random_state=5)
    kf_samples1 = [train_test for train_test in kf.split(samples1)]
    kf_samples0 = [train_test for train_test in kf.split(samples0)]

    test_auc_list, test_aupr_list, test_acc_list = [], [], []
    test_prec_list, test_recall_list, test_f1_list = [], [], []
    train_auc_list, train_aupr_list, train_acc_list = [], [], []
    train_prec_list, train_recall_list, train_f1_list = [], [], []



    all_test_y, all_test_p = [], []
    all_train_y, all_train_p = [], []


    for k in range(args.kfolds):

        samples1_train = samples1[kf_samples1[k][0]]
        samples1_test  = samples1[kf_samples1[k][1]]
        samples0_train = samples0[kf_samples0[k][0]]
        samples0_test  = samples0[kf_samples0[k][1]]

        train_samples = np.concatenate((samples1_train, samples0_train), axis=0)
        test_samples  = np.concatenate((samples1_test,  samples0_test),  axis=0)


        train_adj = make_adj(samples1_train[:, :-1], (pf.shape[0], dss.shape[0]))
        GM_train = compute_gip(train_adj)
        GD_train = compute_gip(train_adj.T)

        P_train = pf * np.where(pf > 0, 1, 0) + GM_train * np.where(pf > 0, 0, 1)
        D_train = dss * np.where(dss > 0, 1, 0) + GD_train * np.where(dss > 0, 0, 1)


        data['ps'] = P_train
        data['ds'] = D_train
        data['train_pd'] = samples1_train[:, :-1]

        test_score, train_score, loss_records = train(data, args, train_samples, test_samples,k)


        test_output = test_score.detach().cpu().numpy().flatten()
        test_targets = test_samples[:, 2]
        train_output = train_score.detach().cpu().numpy().flatten()
        train_targets = train_samples[:, 2]


        all_test_y.append(test_targets.copy())
        all_test_p.append(test_output.copy())
        all_train_y.append(train_targets.copy())
        all_train_p.append(train_output.copy())

        test_fpr, test_tpr, _ = metrics.roc_curve(test_targets, test_output)
        test_auc = metrics.auc(test_fpr, test_tpr)
        test_pr, test_re, test_thresholds = metrics.precision_recall_curve(test_targets, test_output)
        test_aupr = metrics.auc(test_re, test_pr)

        train_fpr, train_tpr, _ = metrics.roc_curve(train_targets, train_output)
        train_auc = metrics.auc(train_fpr, train_tpr)
        train_pr, train_re, train_thresholds = metrics.precision_recall_curve(train_targets, train_output)
        train_aupr = metrics.auc(train_re, train_pr)

        test_f1_scores = [2 * p * r / (p + r + 1e-8) for p, r in zip(test_pr[:-1], test_re[:-1])]
        test_optimal_idx = int(np.argmax(test_f1_scores))
        test_optimal_threshold = float(test_thresholds[test_optimal_idx]) if len(test_thresholds) > 0 else 0.5
        test_preds = (test_output > test_optimal_threshold).astype(int)

        test_acc = metrics.accuracy_score(test_targets, test_preds)
        test_prec = metrics.precision_score(test_targets, test_preds, zero_division=0)
        test_rec = metrics.recall_score(test_targets, test_preds, zero_division=0)
        test_f1 = metrics.f1_score(test_targets, test_preds, zero_division=0)


        train_f1_scores = [2 * p * r / (p + r + 1e-8) for p, r in zip(train_pr[:-1], train_re[:-1])]
        train_optimal_idx = int(np.argmax(train_f1_scores))
        train_optimal_threshold = float(train_thresholds[train_optimal_idx]) if len(train_thresholds) > 0 else 0.5
        train_preds = (train_output > train_optimal_threshold).astype(int)

        train_acc = metrics.accuracy_score(train_targets, train_preds)
        train_prec = metrics.precision_score(train_targets, train_preds, zero_division=0)
        train_rec = metrics.recall_score(train_targets, train_preds, zero_division=0)
        train_f1 = metrics.f1_score(train_targets, train_preds, zero_division=0)

        test_auc_list.append(test_auc);   test_aupr_list.append(test_aupr)
        test_acc_list.append(test_acc);   test_prec_list.append(test_prec)
        test_recall_list.append(test_rec); test_f1_list.append(test_f1)

        train_auc_list.append(train_auc); train_aupr_list.append(train_aupr)
        train_acc_list.append(train_acc); train_prec_list.append(train_prec)
        train_recall_list.append(train_rec); train_f1_list.append(train_f1)

        print(f'fold: {k}')
        print('  Test Metrics:')
        print(f'    AUC = \t{test_auc:.4f}')
        print(f'    AUPR = \t{test_aupr:.4f}')
        print(f'    Acc = \t{test_acc:.4f}')
        print(f'    Prec = \t{test_prec:.4f}')
        print(f'    Recall = \t{test_rec:.4f}')
        print(f'    F1 = \t{test_f1:.4f}')
        print(f'    thr = \t{test_optimal_threshold:.4f}')


    def avg_std(x):
        return float(np.mean(x)), float(np.std(x))

    test_avg_auc, test_std_auc = avg_std(test_auc_list)
    test_avg_aupr, test_std_aupr = avg_std(test_aupr_list)
    test_avg_acc, test_std_acc = avg_std(test_acc_list)
    test_avg_prec, test_std_prec = avg_std(test_prec_list)
    test_avg_rec, test_std_rec = avg_std(test_recall_list)
    test_avg_f1, test_std_f1 = avg_std(test_f1_list)

    train_avg_auc, train_std_auc = avg_std(train_auc_list)
    train_avg_aupr, train_std_aupr = avg_std(train_aupr_list)
    train_avg_acc, train_std_acc = avg_std(train_acc_list)
    train_avg_prec, train_std_prec = avg_std(train_prec_list)
    train_avg_rec, train_std_rec = avg_std(train_recall_list)
    train_avg_f1, train_std_f1 = avg_std(train_f1_list)

    print(f'fold: {k}')
    print('  Test Metrics:')
    print(f'    AUC = \t{test_avg_auc:.4f} ± \t{test_std_auc:.4f}')
    print(f'    AUPR =\t{test_avg_aupr:.4f} ± \t{test_std_aupr:.4f}')
    print(f'    Acc = \t{test_avg_acc:.4f} ± \t{test_std_acc:.4f}')
    print(f'    Prec = \t{test_avg_prec:.4f} ± \t{test_std_prec:.4f}')
    print(f'    Recall = \t{test_avg_rec:.4f} ± \t{test_std_rec:.4f}')
    print(f'    F1 = \t{test_avg_f1:.4f} ± \t{test_std_f1:.4f}')

if __name__ == '__main__':
    os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=200, metavar='N',help='Number of training epochs.')
    parser.add_argument('--fm', type=int, default=256,help='Length of piRNA feature vector.')
    parser.add_argument('--fd', type=int, default=256,help='Length of dataset (disease) feature vector.')
    parser.add_argument('--wd', type=float, default=1e-3, help='Weight decay (L2 regularization).')
    parser.add_argument('--lr', type=float, default=1e-3,help='Learning rate.')

    parser.add_argument('--in_feats', type=int, default=256,help='Input feature dimension.')
    parser.add_argument('--hid_feats', type=int, default=256,help='Hidden feature dimension.')
    parser.add_argument('--out_feats', type=int, default=256,help='Output feature dimension.')
    parser.add_argument('--num_layers', type=int, default=2,help='Number of GNN layers.')

    parser.add_argument('--random_seed', type=int, default=123,help='Random seed.')
    parser.add_argument('--mlp', type=list, default=[256, 64, 1],help='MLP layer sizes, e.g., [256, 64, 1].')
    parser.add_argument('--neighbor', type=int, default=30,help='Number of neighbors to sample/use.')
    parser.add_argument('--dataset', default='pididata',help='Dataset name.')
    parser.add_argument('--negative_rate', type=float, default=1.0,help='Negative sampling ratio.')
    parser.add_argument('--kfolds', type=int, default=5,help='Number of folds for k-fold cross-validation.')

    parser.add_argument('--ae_weight', type=float, default=1e-3,help='Weight of AE reconstruction loss.')
    parser.add_argument('--gt_layers', type=int, default=2,help='Number of Graph Transformer (GT) layers.')
    parser.add_argument('--gt_heads', type=int, default=4, help='Number of attention heads in GT.')
    parser.add_argument('--gt_dropout', type=float, default=0.1,help='Dropout rate in GT.')
    parser.add_argument('--dropout', type=float, default=0.1,help='General dropout rate.')

    parser.add_argument('--hgt_out_dim', type=int, default=128,help='HGT input/output feature dimension.')
    parser.add_argument('--hgt_head', type=int, default=4,help='Number of attention heads in HGT.')
    parser.add_argument('--hgt_layer', type=int, default=1,help='Number of HGT layers.')

    args = parser.parse_args()
    args.data_dir = '../data/' + args.dataset + '/'

    result(args)