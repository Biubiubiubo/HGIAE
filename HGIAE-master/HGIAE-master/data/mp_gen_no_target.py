import numpy as np
import scipy.sparse as sp
import torch as th
####################################################
# This tool is to generate meta-path based adjacency
# matrix given original links.
####################################################
def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = th.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = th.from_numpy(sparse_mx.data)
    shape = th.Size(sparse_mx.shape)
    return th.sparse.FloatTensor(indices, values, shape)

def normalize_adj(adj):
    """Symmetrically normalize adjacency matrix."""
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt).tocoo()

pa = np.genfromtxt("./acm/pa.txt")
ps = np.genfromtxt("./acm/ps.txt")


A = 7167
P = 4019
S = 60

pa_ = sp.coo_matrix((np.ones(pa.shape[0]), (pa[:, 0], pa[:, 1])), shape=(P, A)).toarray()
ps_ = sp.coo_matrix((np.ones(ps.shape[0]), (ps[:, 0], ps[:, 1])), shape=(P, S)).toarray()

apa = np.matmul(pa_.T, pa_) > 0
apa = sp.coo_matrix(apa)
# sp.save_npz("./acm/apa.npz", apa)

aps = np.matmul(pa_.T, ps_) > 0
apspa = np.matmul(aps, aps.T) > 0

apa = sparse_mx_to_torch_sparse_tensor(normalize_adj(apa))
apspa = sparse_mx_to_torch_sparse_tensor(normalize_adj(apspa))

pap = np.matmul(pa_, pa_.T) > 0
papap = np.matmul(pap, pap.T) > 0
papap = sparse_mx_to_torch_sparse_tensor(normalize_adj(papap))

