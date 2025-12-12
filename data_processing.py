import dgl
import torch
import numpy as np
import networkx as nx


def KNN_matrix(matrix, k, isBool = True):

    num = matrix.shape[0]
    knn_graph = np.zeros(matrix.shape, dtype=float)
    idx_sort = np.argsort(-(matrix - np.eye(num)), axis=1)

    for i in range(num):
        if isBool:
            knn_graph[i, idx_sort[i, :k]] = 1
            knn_graph[idx_sort[i, :k], i] = 1
        else:
            knn_graph[i, idx_sort[i, :k]] = matrix[i, idx_sort[i, :k]]
            knn_graph[idx_sort[i, :k], i] = matrix[idx_sort[i, :k], i]

        knn_graph[i, i] = 1
    return knn_graph



def process_similarity_graph(d_data, args):

    pipi_matrix_bool = KNN_matrix(d_data['pf'], args.KNN_neighbor, isBool = True)
    didi_matrix_bool = KNN_matrix(d_data['dss'], args.KNN_neighbor, isBool = True)

    d_data["pipi_matrix"] = pipi_matrix_bool
    d_data["didi_matrix"] = didi_matrix_bool

    pipi_matrix = KNN_matrix(d_data['pf'], args.KNN_neighbor, isBool = False)
    didi_matrix = KNN_matrix(d_data['dss'], args.KNN_neighbor, isBool = False)

    pipi_nx = nx.from_numpy_array(pipi_matrix)
    didi_nx = nx.from_numpy_array(didi_matrix)

    pipi_graph = dgl.from_networkx(pipi_nx)
    didi_graph = dgl.from_networkx(didi_nx)

    pipi_graph.ndata['sim_feature'] = torch.tensor(d_data['pf'])
    didi_graph.ndata['sim_feature'] = torch.tensor(d_data['dss'])

    return pipi_graph, didi_graph



def dgl_heterograph(d_data, drdi):

    l_prdi, l_dipr = [], []

    for i in range(drdi.shape[0]):
        piRNA_id, disease_id = drdi[i, :2]
        l_prdi.append((piRNA_id, disease_id))
        l_dipr.append((disease_id, piRNA_id))


    node_dict = {
        'piRNA': d_data['piRNA_number'],
        'disease': d_data['disease_number']
    }


    heterograph_dict = {
        ('piRNA', 'association', 'disease'): l_prdi,
        ('disease', 'association', 'piRNA'): l_dipr
    }

    heterograph = dgl.heterograph(heterograph_dict, num_nodes_dict=node_dict)

    return heterograph
