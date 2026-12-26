import numpy as np
import pandas as pd
from typing import *
from sklearn.model_selection import train_test_split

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

def sigmoid(z: float) -> float:
    return 1 / (1 + np.exp(-z))

class NeuralNetwork:
    def __init__(self, input_dim, num_classes, n_hidden_layers, m, seed=42):
        layer_sizes = [input_dim] + [m]*n_hidden_layers + [num_classes]

        rng = np.random.default_rng(seed)
        
        self.W = []
        self.b = []

        for i in range(len(layer_sizes) - 1):
            in_dim = layer_sizes[i] # rows equal the number of features (nodes) of previous / dimension of a single entry
            out_dim = layer_sizes[i + 1] # output/ col no. must equal the number of nodes in next layer

            Wi = rng.standard_normal((in_dim, out_dim)) * np.sqrt(2.0 / in_dim)
            bi = np.zeros((1, out_dim))

            self.W.append(Wi)
            self.b.append(bi)

        self.H = []
        self.Z = []

    def feed_forward(self, X):
        self.H = [X]
        self.Z = []

        for i in range(len(self.W)):
            Zi = self.H[i] @ self.W[i] + self.b[i]
            self.Z.append(Zi)

            # if not last layer do ReLU
            if i < len(self.W) - 1:
                Hi = np.maximum(0, Zi)
            # else output
            else:
                shifted = Zi - np.max(Zi, axis=1, keepdims=True)
                exp_z = np.exp(shifted)
                Hi = exp_z / np.sum(exp_z, axis=1, keepdims=True)

            self.H.append(Hi)


        return self.H[-1] # return output


# test
nn = NeuralNetwork(input_dim=57, num_classes=10, n_hidden_layers=2, m=64)
out = nn.feed_forward(np.random.randn(8, 57))
print(out.shape, np.allclose(out.sum(axis=1), 1.0))  # should be (8, 10) True