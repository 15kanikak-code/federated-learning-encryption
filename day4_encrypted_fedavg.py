"""
DAY 4: ENCRYPTED Federated Averaging (Homomorphic Encryption with CKKS)

The problem with Day 2/3: clients send their weights to the server IN PLAIN FORM.
Research has shown that weights/gradients can leak information about the private data.

The fix in this script: HOMOMORPHIC ENCRYPTION (HE).
  - Clients ENCRYPT their weights before sending them.
  - The server ADDS the encrypted weights WITHOUT decrypting them
    (that is the "homomorphic" magic: math on locked boxes).
  - Only the clients (who hold the secret key) can decrypt the average.

We use the CKKS scheme from the TenSEAL library. CKKS works on real numbers
(like model weights) and gives a tiny approximation error (about 0.000001).

Install once:   pip install tenseal
Run:            python day4_encrypted_fedavg.py
Time on a laptop CPU: about 5-10 minutes.
Saves the graph day4_plain_vs_encrypted.png
"""

import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
import tenseal as ts                 # the homomorphic encryption library
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# =====================================================================
# PART A: A TINY DEMO OF HOMOMORPHIC ENCRYPTION (read this output first!)
# =====================================================================
print("=" * 60)
print("PART A: Homomorphic encryption demo")
print("=" * 60)

# 1. Create the encryption "context": the settings + the keys.
#    poly_modulus_degree = 8192 -> security level and how many numbers fit in one box (4096).
context = ts.context(ts.SCHEME_TYPE.CKKS,
                     poly_modulus_degree=8192,
                     coeff_mod_bit_sizes=[60, 40, 40, 60])
context.global_scale = 2 ** 40      # precision of the numbers
context.generate_galois_keys()

# 2. Two "clients" each have some private numbers (pretend these are weights).
client_a = [0.5, 1.2, -0.3]
client_b = [0.1, 0.8, 0.7]

# 3. Each client ENCRYPTS its numbers.
enc_a = ts.ckks_vector(context, client_a)
enc_b = ts.ckks_vector(context, client_b)
print(f"Client A private numbers:  {client_a}")
print(f"Client B private numbers:  {client_b}")
print(f"What the server sees for A: {enc_a.serialize()[:40]}...  (unreadable bytes)")

# 4. The SERVER adds them and multiplies by 1/2 -> the AVERAGE, all while encrypted.
enc_avg = (enc_a + enc_b) * 0.5

# 5. A client with the secret key DECRYPTS the result.
result = enc_avg.decrypt()
print(f"Decrypted average:         {[round(x, 6) for x in result]}")
print(f"Correct average:           {[(a + b) / 2 for a, b in zip(client_a, client_b)]}")
print("-> The server computed the average without ever seeing the numbers!\n")

# =====================================================================
# PART B: ENCRYPTED FedAvg ON MNIST (compare with normal FedAvg)
# =====================================================================
NUM_CLIENTS = 5
ROUNDS = 5
BATCH_SIZE = 64
LEARNING_RATE = 0.01

transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_data, batch_size=1000)

torch.manual_seed(0)
shuffled = torch.randperm(len(train_data)).tolist()
piece = len(train_data) // NUM_CLIENTS
client_loaders = [DataLoader(Subset(train_data, shuffled[c * piece:(c + 1) * piece]),
                             batch_size=BATCH_SIZE, shuffle=True) for c in range(NUM_CLIENTS)]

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
    for images, labels in loader:
        loss = loss_fn(local_model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return local_model

# Helpers: turn all weights into ONE long list of numbers, and back again.
def flatten_weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])

def load_flat_weights(model, flat):
    position = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(flat[position:position + n].view_as(p))
            position += n

# ---- The server only gets a PUBLIC copy of the context: it can compute, but NOT decrypt.
secret_context = context                          # kept by the clients
public_context = context.copy()
public_context.make_context_public()              # removes the secret key
print(f"Can the server decrypt?  has secret key = {public_context.has_secret_key()}\n")

def run(encrypted):
    torch.manual_seed(42)                          # same starting model for both runs
    global_model = SimpleNet()
    history = [test_accuracy(global_model)]
    total_time, message_bytes = 0.0, 0
    name = "ENCRYPTED FedAvg" if encrypted else "PLAIN FedAvg"
    print(f"===== {name} =====")

    for rnd in range(1, ROUNDS + 1):
        local_models = [client_train(global_model, client_loaders[c]) for c in range(NUM_CLIENTS)]
        start = time.time()                        # time ONLY the send + aggregate part

        if not encrypted:
            # Plain: the server sees every client's weights directly.
            flats = [flatten_weights(m) for m in local_models]
            message_bytes = flats[0].numel() * 4   # 4 bytes per float
            new_flat = torch.stack(flats).mean(dim=0)
        else:
            # One encrypted "box" holds at most 4096 numbers (poly_modulus_degree / 2).
            # Our model has 101,770 weights, so each client fills 25 boxes.
            BOX = 4096

            # 1. Each client encrypts its weights, box by box, and sends the encrypted bytes.
            messages = []                          # messages[client] = list of encrypted boxes
            for m in local_models:
                flat = flatten_weights(m).tolist()
                boxes = [ts.ckks_vector(secret_context, flat[i:i + BOX]).serialize()
                         for i in range(0, len(flat), BOX)]
                messages.append(boxes)
            message_bytes = sum(len(b) for b in messages[0])

            # 2. The server averages each box across clients, using only the PUBLIC context.
            avg_boxes = []
            for b in range(len(messages[0])):
                enc_sum = ts.ckks_vector_from(public_context, messages[0][b])
                for c in range(1, NUM_CLIENTS):
                    enc_sum = enc_sum + ts.ckks_vector_from(public_context, messages[c][b])
                avg_boxes.append((enc_sum * (1.0 / NUM_CLIENTS)).serialize())   # sent back

            # 3. The clients decrypt the averaged boxes with their secret key.
            decrypted = []
            for box in avg_boxes:
                decrypted += ts.ckks_vector_from(secret_context, box).decrypt()
            new_flat = torch.tensor(decrypted)

        agg_time = time.time() - start
        total_time += agg_time
        load_flat_weights(global_model, new_flat)
        history.append(test_accuracy(global_model))
        print(f"Round {rnd}: global accuracy = {history[-1]:.2f}%   "
              f"(aggregation time this round: {agg_time:.3f}s)")

    return history, total_time / ROUNDS, message_bytes

plain_hist, plain_time, plain_bytes = run(encrypted=False)
enc_hist, enc_time, enc_bytes = run(encrypted=True)

# ---------------- RESULTS TABLE ----------------
print("\n" + "=" * 60)
print(f"{'':28}{'PLAIN':>14}{'ENCRYPTED':>14}")
print(f"{'Final accuracy (%)':28}{plain_hist[-1]:>14.2f}{enc_hist[-1]:>14.2f}")
print(f"{'Aggregation time/round (s)':28}{plain_time:>14.3f}{enc_time:>14.3f}")
print(f"{'Message size per client (MB)':28}{plain_bytes / 1e6:>14.2f}{enc_bytes / 1e6:>14.2f}")
print("=" * 60)
print(f"Encryption made aggregation {enc_time / max(plain_time, 1e-6):.0f}x slower "
      f"and messages {enc_bytes / plain_bytes:.0f}x bigger, "
      f"with an accuracy difference of only {abs(plain_hist[-1] - enc_hist[-1]):.2f}%.")

# ---------------- GRAPH ----------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

ax1.plot(range(ROUNDS + 1), plain_hist, marker="o", color="blue", label="Plain", linewidth=3)
ax1.plot(range(ROUNDS + 1), enc_hist, marker="x", color="orange", label="Encrypted (CKKS)",
         linestyle="--", markersize=10)
ax1.set_title("Accuracy: almost identical")
ax1.set_xlabel("Round")
ax1.set_ylabel("Test accuracy (%)")
ax1.set_xticks(range(ROUNDS + 1))
ax1.set_ylim(0, 100)
ax1.legend()
ax1.grid(alpha=0.3)

ax2.bar(["Plain", "Encrypted"], [plain_time, enc_time], color=["blue", "orange"])
ax2.set_title("Aggregation time per round (seconds)")
for i, v in enumerate([plain_time, enc_time]):
    ax2.text(i, v, f"{v:.3f}s", ha="center", va="bottom")

ax3.bar(["Plain", "Encrypted"], [plain_bytes / 1e6, enc_bytes / 1e6], color=["blue", "orange"])
ax3.set_title("Message size per client (MB)")
for i, v in enumerate([plain_bytes / 1e6, enc_bytes / 1e6]):
    ax3.text(i, v, f"{v:.2f} MB", ha="center", va="bottom")

fig.suptitle("Day 4: Plain vs Encrypted FedAvg — the cost of privacy")
plt.tight_layout()
plt.savefig("day4_plain_vs_encrypted.png")
print("\nDone! Graph saved as day4_plain_vs_encrypted.png")
