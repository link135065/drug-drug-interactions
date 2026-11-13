import numpy as np
import torch

# --- Fix PyTorch 2.6 weights_only=True issue for OGB datasets ---
_real_torch_load = torch.load
def torch_load_fullpickle(*args, **kwargs):
    kwargs["weights_only"] = False
    return _real_torch_load(*args, **kwargs)
torch.load = torch_load_fullpickle

# Allowlist NumPy internals used in OGB split files
torch.serialization.add_safe_globals([
    np.core.multiarray._reconstruct,
    np.ndarray,
    np.dtype,
])

# --- Load ogbl-ddi dataset ---
from ogb.linkproppred import LinkPropPredDataset
dataset = LinkPropPredDataset(name="ogbl-ddi", root="dataset/")
split_edge = dataset.get_edge_split()

# --- Convert dataset dict → PyG Data object ---
from torch_geometric.data import Data

graph_dict = dataset[0]
edge_index = torch.tensor(graph_dict["edge_index"], dtype=torch.long)

data = Data(
    edge_index=edge_index,
    num_nodes=graph_dict["num_nodes"]
)

# --- Visualize a subgraph of the DDI network ---
# import matplotlib.pyplot as plt
# import networkx as nx
# from torch_geometric.utils import to_networkx

# G = to_networkx(data, to_undirected=True)

# sub_nodes = list(range(50))  # visualize first 300 drugs
# H = G.subgraph(sub_nodes)

# plt.figure(figsize=(10, 10))
# nx.draw(H, node_size=20, width=0.4, edge_color="green")
# plt.title("Subgraph of ogbl-ddi (first 300 drugs)")
# plt.show()



# --- Print information about the ogbl-ddi dataset ---

print("\n=== ogbl-ddi Dataset Information ===")

# The raw dictionary from OGB
graph_dict = dataset[0]

# Basic graph stats
num_nodes = graph_dict["num_nodes"]
num_edges = graph_dict["edge_index"].shape[1]

print(f"Number of nodes (drugs): {num_nodes}")
print(f"Number of edges (drug-drug interactions): {num_edges}")

# Node features?
if "node_feat" in graph_dict and graph_dict["node_feat"] is not None:
    print(f"Node features shape: {graph_dict['node_feat'].shape}")
else:
    print("Node features: None (ogbl-ddi has no built-in drug features)")

# Edge meaning
print("Edges represent: Known drug-drug interactions (DDIs).")
print("Each edge (u, v) means drug u interacts with drug v.")

# Show a few example edges
edge_index_np = graph_dict["edge_index"]
print("\nExample interactions (first 10 edges):")
for i in range(min(10, edge_index_np.shape[1])):
    u, v = edge_index_np[:, i]
    print(f"  Drug {u} interacts with Drug {v}")

# Graph density estimate
density = num_edges / (num_nodes * (num_nodes - 1))
print(f"\nApproximate graph density: {density:.6f}")

print("\nRaw keys in graph_dict:", list(graph_dict.keys()))
print("=====================================\n")

# --- Print 10 random node IDs from ogbl-ddi ---

import random

print("\n=== 10 Random Node IDs (each node = a drug) ===")

for node_id in random.sample(range(graph_dict["num_nodes"]), 10):
    print(f"Node {node_id} (drug with no built-in features)")

print("=====================================\n")
