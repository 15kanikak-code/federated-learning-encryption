"""
DAY 1: Train a small neural network on MNIST (handwritten digits 0-9).

Goal: understand the TRAINING LOOP. Federated learning is just this loop,
run on many clients, plus a step that averages their models.

Run it with:   python day1_train_mnist.py
Time on a normal laptop CPU: about 1-3 minutes.
"""

import torch                      # the main deep learning library
import torch.nn as nn             # building blocks for neural networks (layers)
import torch.optim as optim       # optimizers: the rules for updating weights
from torchvision import datasets, transforms   # ready-made datasets like MNIST
from torch.utils.data import DataLoader         # feeds data in small batches

# ---------------------------------------------------------------
# 1. SETTINGS (change these later in the experiments!)
# ---------------------------------------------------------------
BATCH_SIZE = 64       # how many images the model sees before each update
LEARNING_RATE = 0.01  # how big each update step is
EPOCHS = 3            # how many times we go through the full training data
torch.manual_seed(42) # fixes randomness so you get the same result every run

# ---------------------------------------------------------------
# 2. DATA
# ---------------------------------------------------------------
# ToTensor turns an image into numbers between 0 and 1.
transform = transforms.ToTensor()

# Downloads MNIST the first time (about 11 MB) into a folder called "data".
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)

print(f"Training images: {len(train_data)}, Test images: {len(test_data)}")

# DataLoader gives us the data in batches. shuffle=True mixes the order each epoch.
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

# ---------------------------------------------------------------
# 3. MODEL: a simple network with one hidden layer
# ---------------------------------------------------------------
# Each image is 28x28 = 784 pixels. The output is 10 scores, one per digit.
class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()          # 28x28 image -> list of 784 numbers
        self.hidden = nn.Linear(784, 128)    # 784 inputs -> 128 hidden neurons
        self.relu = nn.ReLU()                # adds non-linearity (lets it learn curves)
        self.output = nn.Linear(128, 10)     # 128 hidden -> 10 digit scores

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.hidden(x))
        return self.output(x)

model = SimpleNet()

# Count the weights. In FL, THESE are what clients send to the server.
num_params = sum(p.numel() for p in model.parameters())
print(f"Model has {num_params:,} weights")

# ---------------------------------------------------------------
# 4. LOSS AND OPTIMIZER
# ---------------------------------------------------------------
# Loss = how wrong the model is. CrossEntropy is standard for classification.
loss_fn = nn.CrossEntropyLoss()
# SGD = Stochastic Gradient Descent: nudge every weight to reduce the loss.
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

# ---------------------------------------------------------------
# 5. TEST FUNCTION: what % of test images does the model get right?
# ---------------------------------------------------------------
def test_accuracy(model):
    model.eval()                     # switch to "evaluation mode"
    correct = 0
    with torch.no_grad():            # no learning here, just checking
        for images, labels in test_loader:
            scores = model(images)
            predictions = scores.argmax(dim=1)   # the digit with the highest score
            correct += (predictions == labels).sum().item()
    return 100 * correct / len(test_data)

print(f"Accuracy BEFORE training: {test_accuracy(model):.2f}%  (random guessing = ~10%)")

# ---------------------------------------------------------------
# 6. THE TRAINING LOOP  <-- the most important part
# ---------------------------------------------------------------
for epoch in range(EPOCHS):
    model.train()                    # switch to "training mode"
    for images, labels in train_loader:
        scores = model(images)              # (a) forward pass: make predictions
        loss = loss_fn(scores, labels)      # (b) measure how wrong they are
        optimizer.zero_grad()               # (c) clear old gradients
        loss.backward()                     # (d) compute gradients: which way to move each weight
        optimizer.step()                    # (e) update the weights a little

    print(f"Epoch {epoch + 1}/{EPOCHS}: last batch loss = {loss.item():.4f}, "
          f"test accuracy = {test_accuracy(model):.2f}%")

# ---------------------------------------------------------------
# 7. SAVE THE MODEL
# ---------------------------------------------------------------
# state_dict() = a dictionary of all the weights.
# In federated learning, clients send exactly this to the server.
torch.save(model.state_dict(), "day1_model.pt")
print("Saved weights to day1_model.pt")
