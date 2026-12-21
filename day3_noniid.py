"""
DAY 3: What happens when clients have DIFFERENT data? (non-IID)

Day 2: every client got a random mix of all 10 digits  -> "IID" data.
Real life is not like that. A hospital sees mostly certain diseases, a phone
user types mostly one language. Each client's data is DIFFERENT -> "non-IID".

This script runs FedAvg TWICE and compares them:
  1. IID:      each client gets a random mix of all digits (like Day 2)
  2. Non-IID:  each client gets ONLY 2 digits
               client 0 -> digits 0,1   client 1 -> digits 2,3   ... client 4 -> digits 8,9

Run:  python day3_noniid.py
Time on a laptop CPU: about 6-12 minutes (it trains twice).
Graphs are SAVED as day3_data_split.png and day3_iid_vs_noniid.png
"""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")               # save graphs to files, no pop-up windows
import matplotlib.pyplot as plt

# ---------------- SETTINGS ----------------
NUM_CLIENTS = 5
ROUNDS = 10
LOCAL_EPOCHS = 1
BATCH_SIZE = 64
LEARNING_RATE = 0.01

# ---------------- DATA ----------------
transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=1000)
all_labels = torch.as_tensor(train_data.targets)     # the digit (0-9) of every training image

# ---------------- TWO WAYS TO SPLIT THE DATA ----------------
def split_iid():
    """Random mix: every client gets all digits (same as Day 2)."""
    torch.manual_seed(0)
    shuffled = torch.randperm(len(train_data)).tolist()
    piece = len(train_data) // NUM_CLIENTS
    return [shuffled[c * piece:(c + 1) * piece] for c in range(NUM_CLIENTS)]

def split_non_iid():
    """Each client gets ONLY 2 digits: client c gets digits 2c and 2c+1."""
    splits = []
    for c in range(NUM_CLIENTS):
        my_digits = [2 * c, 2 * c + 1]
        # find the positions of all images whose label is one of my digits
        mask = (all_labels == my_digits[0]) | (all_labels == my_digits[1])
        splits.append(torch.where(mask)[0].tolist())
    return splits

# ---------------- MODEL + HELPERS (same as Day 2) ----------------
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.hidden = nn.Linear(784, 128)
        self.relu = nn.ReLU()
        self.output = nn.Linear(128, 10)

    def forward(self, x):
        return self.output(self.relu(self.hidden(self.flatten(x))))

def test_accuracy(model):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return 100 * correct / len(test_data)

def client_train(global_model, loader):
    local_model = copy.deepcopy(global_model)
    optimizer = optim.SGD(local_model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    local_model.train()
    for _ in range(LOCAL_EPOCHS):
        for images, labels in loader:
            loss = loss_fn(local_model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return local_model

def fed_avg(models):
    averaged = copy.deepcopy(models[0].state_dict())
    for key in averaged:
        averaged[key] = torch.stack([m.state_dict()[key] for m in models]).mean(dim=0)
    return averaged

# ---------------- ONE COMPLETE FEDERATED RUN ----------------
def run_fedavg(splits, name):
    torch.manual_seed(42)                       # same starting model for a fair comparison
    loaders = [DataLoader(Subset(train_data, idx), batch_size=BATCH_SIZE, shuffle=True)
               for idx in splits]
    global_model = SimpleNet()
    global_history = [test_accuracy(global_model)]
    print(f"\n===== {name} =====")
    for rnd in range(1, ROUNDS + 1):
        local_models = [client_train(global_model, loaders[c]) for c in range(NUM_CLIENTS)]
        client_accs = [test_accuracy(m) for m in local_models]
        global_model.load_state_dict(fed_avg(local_models))
        global_history.append(test_accuracy(global_model))
        print(f"Round {rnd}: clients [{', '.join(f'{a:.1f}' for a in client_accs)}]"
              f"  ->  GLOBAL = {global_history[-1]:.2f}%")
    return global_history, client_accs

iid_splits = split_iid()
non_iid_splits = split_non_iid()

# ---------------- GRAPH 1: WHO HAS WHICH DIGITS? ----------------
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, splits, title in [(axes[0], iid_splits, "IID: every client has every digit"),
                          (axes[1], non_iid_splits, "Non-IID: each client has only 2 digits")]:
    bottom = torch.zeros(NUM_CLIENTS)
    for digit in range(10):
        counts = torch.tensor([float((all_labels[idx] == digit).sum()) for idx in splits])
        ax.bar([f"Client {c}" for c in range(NUM_CLIENTS)], counts, bottom=bottom,
               label=f"digit {digit}", color=plt.cm.tab10(digit))
        bottom += counts
    ax.set_title(title)
    ax.set_ylabel("Number of images")
axes[1].legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
fig.suptitle("Day 3, Graph 1: How the data is split across clients")
plt.tight_layout()
plt.savefig("day3_data_split.png")
plt.close()
print("Saved day3_data_split.png")

# ---------------- TRAIN BOTH WAYS ----------------
iid_history, iid_clients = run_fedavg(iid_splits, "IID (mixed data)")
non_iid_history, non_iid_clients = run_fedavg(non_iid_splits, "NON-IID (2 digits per client)")

# ---------------- GRAPH 2: IID vs NON-IID ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

ax1.plot(range(ROUNDS + 1), iid_history, marker="o", color="green", label="IID")
ax1.plot(range(ROUNDS + 1), non_iid_history, marker="o", color="red", label="Non-IID")
ax1.set_title("Global model accuracy per round")
ax1.set_xlabel("Round")
ax1.set_ylabel("Test accuracy (%)")
ax1.set_xticks(range(ROUNDS + 1))
ax1.set_ylim(0, 100)
ax1.grid(alpha=0.3)
ax1.legend()

x = range(NUM_CLIENTS)
ax2.bar([i - 0.2 for i in x], iid_clients, width=0.4, color="green", label="IID")
ax2.bar([i + 0.2 for i in x], non_iid_clients, width=0.4, color="red", label="Non-IID")
ax2.set_xticks(list(x))
ax2.set_xticklabels([f"Client {c}" for c in x])
ax2.set_title("Each client's OWN model in the last round (before averaging)")
ax2.set_ylabel("Test accuracy on ALL digits (%)")
ax2.set_ylim(0, 100)
ax2.legend()

fig.suptitle("Day 3, Graph 2: IID vs Non-IID federated learning")
plt.tight_layout()
plt.savefig("day3_iid_vs_noniid.png")
plt.close()

print(f"\nFINAL global accuracy:  IID = {iid_history[-1]:.2f}%   Non-IID = {non_iid_history[-1]:.2f}%")
print("Done! Open day3_data_split.png and day3_iid_vs_noniid.png from the VS Code sidebar.")
