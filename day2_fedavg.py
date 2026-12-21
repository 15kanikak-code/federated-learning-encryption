"""
DAY 2: Federated Learning (FedAvg) built BY HAND, no FL library.

The idea:
  - Split MNIST into 5 parts. Each part belongs to one "client" (think: 5 hospitals,
    5 phones). Clients NEVER share their images.
  - Each ROUND:
      1. The server sends the current global model to every client.
      2. Each client trains its own copy on its own data (the Day 1 training loop!).
      3. Each client sends back ONLY its weights (state_dict), not its data.
      4. The server AVERAGES the weights -> new global model.
  - Repeat for several rounds.

This is exactly the algorithm from McMahan et al. 2017 ("FedAvg").

Run:  python day2_fedavg.py
Time on a laptop CPU: about 3-6 minutes.
The graph is SAVED as day2_fedavg.png (open it from the VS Code sidebar).
"""

import copy                         # to make independent copies of the model
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")               # save graphs to files instead of popping up windows
import matplotlib.pyplot as plt

# ---------------- SETTINGS ----------------
NUM_CLIENTS = 5       # how many clients take part
ROUNDS = 10           # how many times the server collects and averages
LOCAL_EPOCHS = 1      # how many epochs each client trains per round
BATCH_SIZE = 64
LEARNING_RATE = 0.01
torch.manual_seed(42)

# ---------------- DATA ----------------
transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=1000)

# ---------------- SPLIT THE DATA ACROSS CLIENTS ----------------
# Shuffle all 60,000 image positions, then cut them into 5 equal pieces.
# Each client gets 12,000 random images (all digits mixed = "IID" data).
all_indices = torch.randperm(len(train_data)).tolist()
piece = len(train_data) // NUM_CLIENTS
client_loaders = []
for c in range(NUM_CLIENTS):
    my_indices = all_indices[c * piece:(c + 1) * piece]
    my_data = Subset(train_data, my_indices)          # this client's private data
    client_loaders.append(DataLoader(my_data, batch_size=BATCH_SIZE, shuffle=True))
    print(f"Client {c}: {len(my_data)} images")

# ---------------- MODEL (same as Day 1) ----------------
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.output = nn.Linear(128, 10)

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.hidden(x))
        return self.output(x)

def test_accuracy(model):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return 100 * correct / len(test_data)

# ---------------- CLIENT SIDE: train locally ----------------
def client_train(global_model, loader):
    """A client gets the global model, trains it on ITS OWN data, returns the new weights."""
    local_model = copy.deepcopy(global_model)       # its own copy, so others are not affected
    optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    local_model.train()
    for _ in range(LOCAL_EPOCHS):
        for images, labels in loader:                # the Day 1 training loop
            loss = loss_fn(local_model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return local_model.state_dict(), local_model

# ---------------- SERVER SIDE: average the weights ----------------
def fed_avg(weight_list):
    """Average every weight across all clients. THIS is the heart of FedAvg."""
    averaged = copy.deepcopy(weight_list[0])
    for key in averaged:                             # e.g. "hidden.weight", "output.bias"
        stacked = torch.stack([w[key] for w in weight_list])   # shape: (clients, ...)
        averaged[key] = stacked.mean(dim=0)          # simple average (clients have equal data)
    return averaged

# ---------------- THE FEDERATED TRAINING ----------------
global_model = SimpleNet()
global_history = [test_accuracy(global_model)]               # round 0 = before training
client_history = [[] for _ in range(NUM_CLIENTS)]            # each client's accuracy per round
print(f"\nRound 0 (before training): global accuracy = {global_history[0]:.2f}%")

for rnd in range(1, ROUNDS + 1):
    collected_weights = []
    for c in range(NUM_CLIENTS):
        weights, local_model = client_train(global_model, client_loaders[c])
        collected_weights.append(weights)
        client_history[c].append(test_accuracy(local_model))   # how good is this client alone?

    global_model.load_state_dict(fed_avg(collected_weights))   # server: average and update
    global_history.append(test_accuracy(global_model))

    client_accs = ", ".join(f"{client_history[c][-1]:.1f}" for c in range(NUM_CLIENTS))
    print(f"Round {rnd}: clients [{client_accs}]  ->  GLOBAL after averaging = {global_history[-1]:.2f}%")

# ---------------- GRAPH ----------------
plt.figure(figsize=(9, 5))
for c in range(NUM_CLIENTS):
    plt.plot(range(1, ROUNDS + 1), client_history[c], linestyle="--", alpha=0.6,
             label=f"Client {c} (before averaging)")
plt.plot(range(ROUNDS + 1), global_history, marker="o", linewidth=3, color="black",
         label="GLOBAL model (after averaging)")
plt.title("Day 2: Federated Averaging with 5 clients (IID data)")
plt.xlabel("Round")
plt.ylabel("Test accuracy (%)")
plt.xticks(range(ROUNDS + 1))
plt.ylim(0, 100)
plt.grid(alpha=0.3)
plt.legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig("day2_fedavg.png")
print("\nDone! Graph saved as day2_fedavg.png  (click it in the VS Code sidebar to view)")
