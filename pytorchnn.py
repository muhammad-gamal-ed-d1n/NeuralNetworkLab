import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import copy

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

# print(le.classes_)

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


torch.manual_seed(42)
model = PyTorchMLP(input_dim=57, num_classes=10, n_hidden_layers=2, m=64)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # performs stochastic GD using the model and alpha = 0.01

# metrics for early stoppage
epochs = 200
patience = 15
best_val_loss = float('inf') # initial best loss
best_weights = None
patience_counter = 0

for epoch in range(epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad() # clear old gradients
        logits = model(X_batch) # forward pass
        loss = criterion(logits, y_batch)
        loss.backward() # calculate new gradients
        optimizer.step() # update Wi and bi

        model.eval()
        with torch.no_grad(): # disable gradient tracking for performance. mesh me7tageeno
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_weights = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

    # restore best weights
    model.load_state_dict(best_weights)
        
model.eval()
with torch.no_grad():
    test_logits = model(X_test_t)
    preds = torch.argmax(test_logits, dim=1)
    test_acc = (preds == y_test_t).float().mean().item()

print(f"PyTorch Test Accuracy: {test_acc:.4f}")