import pytest
import dgl
import torch

def test_obtain_subgraph_of_dgl():

    g1 = dgl.graph(([0, 1], [1, 2]), num_nodes=3)
    g2 = dgl.graph(([0, 1], [1, 0]), num_nodes=2)

    batched = dgl.batch([g1, g2])
    batched.ndata['x'] = torch.arange(batched.num_nodes())
    print("Original node features:", batched.ndata['x'])

    print(batched.edges())

    idx = (batched.edges()[0] == batched.edges()[1]).nonzero()[:, 0]
    print(idx)

    new_batched = dgl.edge_subgraph(batched, idx, relabel_nodes=False )

    print("New node features:", new_batched.ndata['x'])  # Same order

    print('original adj mat:', batched.adjacency_matrix(scipy_fmt='csr').toarray())
    print('new adj mat:', new_batched.adjacency_matrix(scipy_fmt='csr').toarray())

    

if __name__ == "__main__":
    pytest.main()
