import copy
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

df = pd.read_csv('features_30_sec.csv')
X = df.drop(columns=['filename', 'length', 'label'])
y = df['label']

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_test, X_val, y_test, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# encode labels into integers
le = LabelEncoder()
y_train_int = le.fit_transform(y_train)
y_val_int = le.transform(y_val)
y_test_int = le.transform(y_test)

# turn np arrays into tensors
X_train_t = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_t = torch.tensor(y_train_int, dtype=torch.long)

X_val_t = torch.tensor(X_val_scaled, dtype=torch.float32)
y_val_t = torch.tensor(y_val_int, dtype=torch.long)

X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_t = torch.tensor(y_test_int, dtype=torch.long)

# data loader object init
train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)


class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, num_classes, n_hidden_layers, m):
        super().__init__()

        layers = []
        in_dim = input_dim

        for _ in range(n_hidden_layers):
            linear = nn.Linear(in_dim, m) # Hi @ Wi + bi
            nn.init.kaiming_normal_(linear.weight, nonlinearity='relu') # He initialization
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            in_dim = m

        # final output layer
        out_layer = nn.Linear(in_dim, num_classes)
        nn.init.kaiming_normal_(out_layer.weight, nonlinearity='relu')
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)

        self.net = nn.Sequential(*layers) # pass in layers unpacked *

    def forward(self, x):
        return self.net(x)


def train_pytorch_model(
    n_hidden_layers=1,
    m=32,
    early_stopping=False,
    epochs=50,
    patience=15,
    min_delta=1e-4,
    lr=1e-3,
    weight_decay=1e-2,
):
    torch.manual_seed(42)
    model = PyTorchMLP(input_dim=57, num_classes=10, n_hidden_layers=n_hidden_layers, m=m)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # metrics for early stoppage
    best_val_loss = float('inf') # initial best loss
    best_weights = copy.deepcopy(model.state_dict())
    best_epoch = 1
    stopping_epoch = epochs
    patience_counter = 0

    train_loss_history = []
    val_loss_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad() # clear old gradients
            logits = model(X_batch) # forward pass
            loss = criterion(logits, y_batch)
            loss.backward() # calculate new gradients
            optimizer.step() # update Wi and bi

        model.eval()
        with torch.no_grad(): # disable gradient tracking for performance. mesh me7tageeno
            train_loss = criterion(model(X_train_t), y_train_t).item()
            val_loss = criterion(model(X_val_t), y_val_t).item()

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        if early_stopping:
            if val_loss < best_val_loss - min_delta:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    stopping_epoch = epoch
                    print(f"Early stopping at epoch {epoch}")
                    break

    if early_stopping:
        # restore best weights
        model.load_state_dict(best_weights)

    return model, train_loss_history, val_loss_history, best_epoch, stopping_epoch


def compute_metrics_from_confusion_matrix(cm):
    # row = true label, col = predicted label
    tp = np.diag(cm)
    precision_per_class = np.divide(
        tp, cm.sum(axis=0), out=np.zeros_like(tp, dtype=float), where=cm.sum(axis=0) != 0
    )
    recall_per_class = np.divide(
        tp, cm.sum(axis=1), out=np.zeros_like(tp, dtype=float), where=cm.sum(axis=1) != 0
    )
    f1_per_class = np.divide(
        2 * precision_per_class * recall_per_class,
        precision_per_class + recall_per_class,
        out=np.zeros_like(tp, dtype=float),
        where=(precision_per_class + recall_per_class) != 0,
    )
    accuracy = tp.sum() / cm.sum()
    return [
        float(accuracy),
        float(np.mean(precision_per_class)),
        float(np.mean(recall_per_class)),
        float(np.mean(f1_per_class)),
    ]


def plot_side_by_side_comparison(numpy_scores, pytorch_scores, lab4_accuracy, output_path):
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    bars_np = ax.bar(x - width / 2, numpy_scores, width, label="NumPy MLP (1x32, SGD)")
    bars_pt = ax.bar(x + width / 2, pytorch_scores, width, label="PyTorch MLP (1x32, AdamW)")

    for bars in (bars_np, bars_pt):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.axhline(
        lab4_accuracy,
        color="gray",
        linestyle="--",
        linewidth=1.3,
        label=f"Lab 4 Softmax Accuracy ({lab4_accuracy:.4f})",
    )

    ax.set_ylabel("Test Set Score")
    ax.set_title("NumPy MLP vs. PyTorch MLP Test Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, max(max(numpy_scores), max(pytorch_scores), lab4_accuracy) + 0.12)
    ax.yaxis.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


os.makedirs("results", exist_ok=True)

# 1. Without early stopping
fixed_model, fixed_train_loss, fixed_val_loss, _, _ = train_pytorch_model(
    n_hidden_layers=1, m=32, early_stopping=False, epochs=50, lr=1e-3, weight_decay=1e-2
)

plt.figure(figsize=(9, 6))
epochs_fixed = np.arange(1, len(fixed_train_loss) + 1)
plt.plot(epochs_fixed, fixed_train_loss, label="Training loss")
plt.plot(epochs_fixed, fixed_val_loss, label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("PyTorch Training and Validation Loss Without Early Stopping")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/pytorch_training_without_early_stopping.png", dpi=180)
plt.close()

# 2. With early stopping
model, early_train_loss, early_val_loss, best_epoch, stopping_epoch = train_pytorch_model(
    n_hidden_layers=1, m=32, early_stopping=True, epochs=50, patience=15, lr=1e-3, weight_decay=1e-2
)

plt.figure(figsize=(9, 6))
epochs_early = np.arange(1, len(early_train_loss) + 1)
plt.plot(epochs_early, early_train_loss, label="Training loss")
plt.plot(epochs_early, early_val_loss, label="Validation loss")
plt.axvline(
    stopping_epoch,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Stopping epoch {stopping_epoch}",
)
plt.scatter(
    best_epoch,
    early_val_loss[best_epoch - 1],
    color="green",
    zorder=5,
    label=f"Best epoch {best_epoch}",
)
plt.xlabel("Epoch")
plt.ylabel("Cross-entropy loss")
plt.title("PyTorch Training and Validation Loss With Early Stopping")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/pytorch_training_with_early_stopping.png", dpi=180)
plt.close()

model.eval()
with torch.no_grad():
    test_logits = model(X_test_t)
    preds = torch.argmax(test_logits, dim=1).numpy()

pt_acc = accuracy_score(y_test_int, preds)
pt_prec = precision_score(y_test_int, preds, average="macro", zero_division=0)
pt_rec = recall_score(y_test_int, preds, average="macro", zero_division=0)
pt_f1 = f1_score(y_test_int, preds, average="macro", zero_division=0)

print(f"PyTorch Test Accuracy: {pt_acc:.4f}")
print(f"PyTorch Macro Precision: {pt_prec:.4f}")
print(f"PyTorch Macro Recall: {pt_rec:.4f}")
print(f"PyTorch Macro F1: {pt_f1:.4f}")

# 3. Side-by-side comparison bar chart
numpy_cm = np.array([
    [10, 0, 0, 0, 0, 2, 2, 0, 1, 0],
    [0, 15, 0, 0, 0, 0, 0, 0, 0, 0],
    [2, 0, 10, 0, 0, 2, 0, 0, 0, 1],
    [0, 0, 0, 8, 1, 0, 2, 1, 1, 2],
    [1, 0, 0, 0, 12, 0, 0, 0, 2, 0],
    [1, 0, 0, 0, 0, 13, 0, 0, 0, 1],
    [1, 0, 1, 2, 1, 0, 9, 0, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 14, 1, 0],
    [0, 0, 0, 1, 1, 0, 0, 0, 11, 2],
    [0, 0, 1, 2, 0, 0, 0, 2, 0, 10],
])
numpy_scores = compute_metrics_from_confusion_matrix(numpy_cm)
pytorch_scores = [pt_acc, pt_prec, pt_rec, pt_f1]

plot_side_by_side_comparison(
    numpy_scores=numpy_scores,
    pytorch_scores=pytorch_scores,
    lab4_accuracy=0.7600,
    output_path="results/model_comparison_bar.png",
)
print("Saved: results/model_comparison_bar.png")