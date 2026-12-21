"""
DAY 1 (with graphs): the same training as day1_train_mnist.py,
but now you can SEE what is happening.

You will get 3 windows (close each one to continue):
  1. What the data looks like: 10 sample images with their labels
  2. Learning curves: loss going down, accuracy going up
  3. The model's guesses on test images (green = right, red = wrong)

The pictures are also saved as PNG files in your folder.

First install matplotlib once:   pip install matplotlib
Then run:                        python day1_with_graphs.py
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt   # the library that draws graphs

# ---------------- SETTINGS ----------------
BATCH_SIZE = 64
LEARNING_RATE = 0.01
EPOCHS = 3
torch.manual_seed(42)

# ---------------- DATA ----------------
transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True, transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True, transform=transform)
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

# ---------------- GRAPH 1: WHAT THE DATA LOOKS LIKE ----------------
# Each image is a 28x28 grid of numbers between 0 (black) and 1 (white).
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    image, label = train_data[i]
    ax.imshow(image.squeeze(), cmap="gray")   # squeeze: 1x28x28 -> 28x28
    ax.set_title(f"Label: {label}")
    ax.axis("off")
fig.suptitle("Graph 1: Sample training images (this is what the model learns from)")
plt.tight_layout()
plt.savefig("graph1_sample_images.png")
plt.show()   # close the window to continue

# ---------------- MODEL ----------------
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

model = SimpleNet()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

def test_accuracy(model):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(dim=1) == labels).sum().item()
    return 100 * correct / len(test_data)

# ---------------- TRAINING (now we RECORD the numbers) ----------------
loss_history = []         # loss after every batch
accuracy_history = []     # test accuracy after every epoch

accuracy_history.append(test_accuracy(model))   # accuracy before training (epoch 0)
print(f"Accuracy BEFORE training: {accuracy_history[0]:.2f}%")

for epoch in range(EPOCHS):
    model.train()
    for images, labels in train_loader:
        loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())     # remember this batch's loss

    acc = test_accuracy(model)
    accuracy_history.append(acc)
    print(f"Epoch {epoch + 1}/{EPOCHS}: test accuracy = {acc:.2f}%")

# ---------------- GRAPH 2: LEARNING CURVES ----------------
# Loss jumps around a lot batch to batch, so we also draw a smoothed line
# (the average of each group of 100 batches).
smooth = [sum(loss_history[i:i + 100]) / len(loss_history[i:i + 100])
          for i in range(0, len(loss_history), 100)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(loss_history, color="lightgray", label="every batch")
ax1.plot(range(0, len(loss_history), 100), smooth, color="blue", label="smoothed")
ax1.set_title("Loss (how wrong the model is): should go DOWN")
ax1.set_xlabel("Training step (batch)")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(range(EPOCHS + 1), accuracy_history, marker="o", color="green")
ax2.set_title("Test accuracy: should go UP")
ax2.set_xlabel("Epoch (0 = before training)")
ax2.set_ylabel("Accuracy (%)")
ax2.set_ylim(0, 100)
ax2.set_xticks(range(EPOCHS + 1))
for x, y in enumerate(accuracy_history):
    ax2.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center")

fig.suptitle("Graph 2: Learning curves")
plt.tight_layout()
plt.savefig("graph2_learning_curves.png")
plt.show()

# ---------------- GRAPH 3: THE MODEL'S GUESSES ----------------
model.eval()
images, labels = next(iter(test_loader))       # 1000 test images
with torch.no_grad():
    predictions = model(images).argmax(dim=1)

fig, axes = plt.subplots(3, 6, figsize=(12, 7))
for i, ax in enumerate(axes.flat):
    ax.imshow(images[i].squeeze(), cmap="gray")
    is_right = predictions[i] == labels[i]
    ax.set_title(f"Guess: {predictions[i].item()}  (true: {labels[i].item()})",
                 color="green" if is_right else "red", fontsize=9)
    ax.axis("off")
fig.suptitle("Graph 3: Model's guesses on NEW test images (green = right, red = wrong)")
plt.tight_layout()
plt.savefig("graph3_predictions.png")
plt.show()

print("Done! Graphs saved as graph1_sample_images.png, graph2_learning_curves.png, graph3_predictions.png")
