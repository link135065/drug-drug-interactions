from pathlib import Path
import time
import numpy as np
import torch
from ogb.linkproppred import LinkPropPredDataset, Evaluator
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import Data
dataset_root = Path("dataset")
dataset_directory = dataset_root / "ogbl_ddi"
if not dataset_directory.is_dir():
    raise FileNotFoundError(f"Dataset directory not found: {dataset_directory}")

# OGB's preprocessed files are trusted legacy pickles. PyTorch 2.6 otherwise
# attempts a weights-only load and rejects its pickle protocol.
original_torch_load = torch.load

def load_ogb_pickle(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return original_torch_load(*args, **kwargs)

torch.load = load_ogb_pickle
try:
    dataset = LinkPropPredDataset(name="ogbl-ddi", root=str(dataset_root))
    split_edge = dataset.get_edge_split()
    graph_dict = dataset[0]
finally:
    torch.load = original_torch_load
data = Data(
    edge_index=torch.as_tensor(graph_dict["edge_index"], dtype=torch.long),
    num_nodes=graph_dict["num_nodes"],
)

train_edges = split_edge["train"]["edge"]
validation_edges = split_edge["valid"]["edge"]
test_edges = split_edge["test"]["edge"]

print(f"Loaded {dataset_directory}")
print(f"Number of nodes: {data.num_nodes}")
print(f"Number of edges: {data.num_edges}")
print(f"Train edges: {train_edges.shape[0]}")
print(f"Validation edges: {validation_edges.shape[0]}")
print(f"Test edges: {test_edges.shape[0]}")
print(f"Graph keys: {list(graph_dict.keys())}")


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
    degree = np.count_nonzero(graph_dict["edge_index"] == node_id)
    print(f"Node {node_id} - {degree} interactions")

print("=====================================\n")



#1.
# embedding gives each node a vector to learn its interactions
#  with other nodes. This is a common technique in graph neural networks and link prediction tasks, where each node is represented by a dense vector (embedding) that captures its properties and relationships in the graph. The embeddings can be learned during training to improve the model's performance on tasks such as predicting interactions between drugs.

import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

NUM_NODES = data.num_nodes
EMB_DIM = 128  # Typical latent dimension (64, 128, or 256)
DROPOUT = 0.3  # Dropout rate for regularization (default: 0.3)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GraphEncoder(nn.Module):

  def __init__(self, num_nodes, emb_dim, dropout=0.3):
    super().__init__()
    # Create embedding and initialize it with Xavier uniform distribution.
    # This makes the init weights not too small or large, which can lead to better convergence.
    self.emb = nn.Embedding(num_nodes, emb_dim)
    nn.init.xavier_uniform_(self.emb.weight)

    # Layer 1 & Layer 2 of Message Passing.
    # First convulution layer then batch normalization to stabilize coeffs in weights
    # Covers  roughly 250,000 edges, 1/8 of edges, but should cover most nodes.
    self.conv1 = SAGEConv(emb_dim, emb_dim)
    self.bn1 = nn.BatchNorm1d(emb_dim)

    self.conv2 = SAGEConv(emb_dim, emb_dim)
    self.bn2 = nn.BatchNorm1d(emb_dim)

    self.dropout = dropout

  def forward(self, edge_index):
    # Start with the raw lookup vectors for all 4,267 drugs
    x = self.emb.weight

    # First Hop
    x = self.conv1(x, edge_index)  # Aggregate 1-hop neighbors
    x = self.bn1(x)  # Stabilize numbers
    x = F.relu(x)  # Non-linearity
    x = F.dropout(x, p=self.dropout, training=self.training)

    # Second Hop
    x = self.conv2(x, edge_index)  # Aggregate 2-hop neighbors
    x = self.bn2(x)

    return x  # Returns a [4267, 128] matrix of updated drug profiles

class LinkDecoder(nn.Module):

  def __init__(self, emb_dim, dropout=0.3):
    super().__init__()
    self.network = nn.Sequential(
        nn.Linear(emb_dim, emb_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(emb_dim, 1),  # Outputs a single raw score (logit) Turn into sigmoid later
    )

  def forward(self, h, edge_pairs):
    # edge_pairs has shape [4267, 2]
    drug_a = edge_pairs[:, 0]
    drug_b = edge_pairs[:, 1]

    # Combines embedding vectors into one
    pair_vector = h[drug_a] * h[drug_b]

    # Pass through the fully connected model to get 1 score per pair
    score = self.network(pair_vector)
    return score.squeeze(-1)  # Shape: [4267]


class DDIModel(nn.Module):

  def __init__(self, num_nodes, emb_dim, dropout=0.3):
    super().__init__()
    self.encoder = GraphEncoder(num_nodes, emb_dim, dropout)
    self.decoder = LinkDecoder(emb_dim, dropout)


def train_epoch(
    model, train_loader, adj_edge_index, optimizer, num_nodes, device, epoch, epochs
):
  model.train()  # Turns ON Dropout and BatchNorm training behavior
  total_loss = 0
  num_batches = len(train_loader)

  for batch_number, pos_edge in enumerate(train_loader, start=1):
    pos_edge = pos_edge.to(device)  # Shape: [65536, 2]
    optimizer.zero_grad()  # 1. Clear old gradients from previous batch

    # 2. ENCODE: Generate fresh 128-dim embeddings for all 4,267 drugs
    h = model.encoder(adj_edge_index)

    # 3. DECODE POSITIVES: Score the 65,536 real drug interactions
    pos_logits = model.decoder(h, pos_edge)

    # 4. NEGATIVE SAMPLING & DECODE: Invent 65,536 random pairs & score them
    from torch_geometric.utils import negative_sampling

    neg_edge = negative_sampling(
        edge_index=adj_edge_index,
        num_nodes=num_nodes,
        num_neg_samples=pos_edge.size(0),
    ).t().contiguous().to(device)
    neg_logits = model.decoder(h, neg_edge)

    # 5. LOSS & BACKPROP: Push pos_logits UP, push neg_logits DOWN
    pos_loss = F.binary_cross_entropy_with_logits(
        pos_logits, torch.ones_like(pos_logits)
    )
    neg_loss = F.binary_cross_entropy_with_logits(
        neg_logits, torch.zeros_like(neg_logits)
    )
    loss = pos_loss + neg_loss

    loss.backward()  # Compute gradients across Decoder, Encoder, and Embedding Table
    optimizer.step()  # Update all weights

    total_loss += loss.item()
    print(
        f"Epoch {epoch}/{epochs} | Batch {batch_number}/{num_batches} "
        f"| Loss: {loss.item():.4f}",
        flush=True,
    )

  return total_loss / num_batches



# Initialize the official OGB grader for ogbl-ddi
evaluator = Evaluator(name='ogbl-ddi')  #


@torch.no_grad()  # 1. Disable gradient tracking (saves VRAM & runs much faster)
def evaluate(model, adj_edge_index, split_edge, evaluator, device):
  model.eval()  # 2. Turn OFF Dropout and freeze BatchNorm running stats

  # 3. Compute node embeddings using ONLY the training graph edges!
  h = model.encoder(adj_edge_index)

  def get_predictions(edge_pairs):
    preds = []
    # Score edges in chunks of 65,536 to keep GPU memory usage low
    for start in range(0, edge_pairs.shape[0], 65536):
      batch_pairs = torch.as_tensor(
          edge_pairs[start : start + 65536], dtype=torch.long
      ).to(device)
      preds.append(model.decoder(h, batch_pairs).cpu())
    return torch.cat(preds, dim=0)

  # 4. Score Validation Set
  pos_valid_pred = get_predictions(split_edge['valid']['edge'])
  neg_valid_pred = get_predictions(split_edge['valid']['edge_neg'])
  valid_hits = evaluator.eval({
      'y_pred_pos': pos_valid_pred,
      'y_pred_neg': neg_valid_pred,
  })['hits@20']

  # 5. Score Test Set
  pos_test_pred = get_predictions(split_edge['test']['edge'])
  neg_test_pred = get_predictions(split_edge['test']['edge_neg'])
  test_hits = evaluator.eval({
      'y_pred_pos': pos_test_pred,
      'y_pred_neg': neg_test_pred,
  })['hits@20']

  test_labels = np.concatenate(
      (
          np.ones(pos_test_pred.shape[0], dtype=np.int64),
          np.zeros(neg_test_pred.shape[0], dtype=np.int64),
      )
  )
  test_scores = np.concatenate(
      (pos_test_pred.numpy(), neg_test_pred.numpy())
  )
  test_roc_auc = roc_auc_score(test_labels, test_scores)
  test_average_precision = average_precision_score(test_labels, test_scores)

  return valid_hits, test_hits, test_roc_auc, test_average_precision


def main():
    # Hyperparameters
    LR = 0.005
    BATCH_SIZE = 65536
    EPOCHS = 20

    device = DEVICE
    print(f"Running on device: {device}", flush=True)

    train_loader = DataLoader(train_edges, batch_size=BATCH_SIZE, shuffle=True)
    print(
        f"Training for {EPOCHS} epochs; batch size {BATCH_SIZE} "
        f"({len(train_loader)} batches per epoch).",
        flush=True,
    )
    adj_edge_index = data.edge_index.to(device)
    model = DDIModel(NUM_NODES, EMB_DIM, DROPOUT).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_valid_hits = 0.0
    final_test_hits = 0.0
    final_test_roc_auc = 0.0
    final_test_average_precision = 0.0

    # Training Loop
    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()
        loss = train_epoch(
            model,
            train_loader,
            adj_edge_index,
            optimizer,
            NUM_NODES,
            device,
            epoch,
            EPOCHS,
        )

        # Evaluate every 5 epochs to keep training fast
        if epoch % 5 == 0 or epoch == 1:
            print(f"Evaluating after epoch {epoch}/{EPOCHS}...", flush=True)
            valid_hits, test_hits, test_roc_auc, test_average_precision = evaluate(
                model, adj_edge_index, split_edge, evaluator, device
            )

            # Save the best model based ONLY on validation performance
            if valid_hits > best_valid_hits:
                best_valid_hits = valid_hits
                final_test_hits = test_hits
                final_test_roc_auc = test_roc_auc
                final_test_average_precision = test_average_precision
                torch.save(model.state_dict(), 'best_sage_model.pt')

            print(
                f"Epoch {epoch:03d}/{EPOCHS} complete | Mean loss: {loss:.4f} | "
                f"Valid Hits@20: {valid_hits:.4f} | Test Hits@20: {test_hits:.4f} | "
                f"Test ROC-AUC: {test_roc_auc:.4f} | "
                f"Test AP: {test_average_precision:.4f} | "
                f"Elapsed: {time.perf_counter() - epoch_start:.1f}s",
                flush=True,
            )

    print("\n--- Training Complete ---")
    print(f"Best Valid Hits@20: {best_valid_hits:.4f}")
    print(f"Final Test Hits@20 (at best validation): {final_test_hits:.4f}")
    print(f"Test ROC-AUC (at best validation): {final_test_roc_auc:.4f}")
    print(
        "Test average precision (at best validation): "
        f"{final_test_average_precision:.4f}"
    )


if __name__ == "__main__":
    main()