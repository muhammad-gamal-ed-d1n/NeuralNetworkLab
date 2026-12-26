import numpy as np
import pandas as pd
from typing import *
from sklearn.model_selection import train_test_split
import os
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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


# Data preprocessing uses only the training set for feature statistics.
X_train_array = np.asarray(X_train, dtype=np.float64)
X_val_array = np.asarray(X_val, dtype=np.float64)
X_test_array = np.asarray(X_test, dtype=np.float64)

feature_mean = np.mean(X_train_array, axis=0)
feature_std = np.std(X_train_array, axis=0)
feature_std_safe = np.where(feature_std > 1e-12, feature_std, 1.0)

X_train_std = (X_train_array - feature_mean) / feature_std_safe
X_val_std = (X_val_array - feature_mean) / feature_std_safe
X_test_std = (X_test_array - feature_mean) / feature_std_safe


def encode_labels(y_train, y_val, y_test):
    # A sorted mapping gives every split the same, consistent class-to-index mapping.
    all_labels = np.asarray(list(y_train) + list(y_val) + list(y_test))
    class_names = sorted(np.unique(all_labels).tolist())
    class_to_index = {class_name: index for index, class_name in enumerate(class_names)}

    y_train_int = np.asarray([class_to_index[label] for label in y_train], dtype=np.int64)
    y_val_int = np.asarray([class_to_index[label] for label in y_val], dtype=np.int64)
    y_test_int = np.asarray([class_to_index[label] for label in y_test], dtype=np.int64)
    return y_train_int, y_val_int, y_test_int, class_names, class_to_index


def one_hot_encode(labels, num_classes):
    targets = np.zeros((labels.shape[0], num_classes), dtype=np.float64)
    targets[np.arange(labels.shape[0]), labels] = 1.0
    return targets


y_train_int, y_val_int, y_test_int, class_names, class_to_index = encode_labels(
    y_train, y_val, y_test
)
y_train_one_hot = one_hot_encode(y_train_int, len(class_names))


def stable_softmax(logits):
    shifted_logits = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted_logits)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def categorical_cross_entropy(probabilities, targets):
    clipped_probabilities = np.clip(probabilities, 1e-12, 1.0)
    losses = -np.sum(targets * np.log(clipped_probabilities), axis=1)
    return float(np.mean(losses))


def predict(model, X):
    probabilities = model.feed_forward(X)
    return np.argmax(probabilities, axis=1)


def accuracy_score_numpy(true_labels, predicted_labels):
    true_labels = np.asarray(true_labels).reshape(-1)
    predicted_labels = np.asarray(predicted_labels).reshape(-1)
    return float(np.mean(true_labels == predicted_labels))


def backpropagate(model, X_batch, targets, learning_rate):
    probabilities = model.feed_forward(X_batch)
    batch_size = X_batch.shape[0]

    # Store gradients from the output layer back to the input layer.
    weight_gradients = [None] * len(model.W)
    bias_gradients = [None] * len(model.b)

    dZ = probabilities - targets
    for layer_index in range(len(model.W) - 1, -1, -1):
        weight_gradients[layer_index] = (model.H[layer_index].T @ dZ) / batch_size
        bias_gradients[layer_index] = np.sum(dZ, axis=0, keepdims=True) / batch_size

        if layer_index > 0:
            dA_previous = dZ @ model.W[layer_index].T
            dZ = dA_previous * (model.Z[layer_index - 1] > 0)

    # Update after all gradients have been calculated from the current batch.
    for layer_index in range(len(model.W)):
        model.W[layer_index] -= learning_rate * weight_gradients[layer_index]
        model.b[layer_index] -= learning_rate * bias_gradients[layer_index]

    return probabilities


def mini_batch_train(model, X_train, y_train_one_hot, y_train_int,
                     X_val, y_val_int, learning_rate, batch_size,
                     max_epochs, seed=42, early_stopping=False,
                     patience=8, min_delta=1e-4):
    rng = np.random.default_rng(seed)
    training_loss_history = []
    validation_loss_history = []
    best_epoch = 0
    stopping_epoch = max_epochs
    patience_counter = 0
    best_validation_loss = float("inf")

    best_weights = [weights.copy() for weights in model.W]
    best_biases = [bias.copy() for bias in model.b]

    for epoch in range(1, max_epochs + 1):
        # Shuffle indices, not the input and target arrays separately.
        shuffled_indices = rng.permutation(X_train.shape[0])

        for start in range(0, X_train.shape[0], batch_size):
            batch_indices = shuffled_indices[start:start + batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train_one_hot[batch_indices]
            backpropagate(model, X_batch, y_batch, learning_rate)

        train_probabilities = model.feed_forward(X_train)
        train_loss = categorical_cross_entropy(train_probabilities, y_train_one_hot)

        val_probabilities = model.feed_forward(X_val)
        val_targets = one_hot_encode(y_val_int, val_probabilities.shape[1])
        val_loss = categorical_cross_entropy(val_probabilities, val_targets)

        training_loss_history.append(train_loss)
        validation_loss_history.append(val_loss)

        all_finite = (
            np.all(np.isfinite(train_loss))
            and np.all(np.isfinite(val_loss))
            and all(np.all(np.isfinite(weights)) for weights in model.W)
            and all(np.all(np.isfinite(bias)) for bias in model.b)
            and all(np.all(np.isfinite(probabilities)) for probabilities in
                    [train_probabilities, val_probabilities])
        )
        if not all_finite:
            raise FloatingPointError("NaN or infinity detected during training")

        if early_stopping:
            if val_loss < best_validation_loss - min_delta:
                best_validation_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                best_weights = [weights.copy() for weights in model.W]
                best_biases = [bias.copy() for bias in model.b]
            else:
                patience_counter += 1

            if patience_counter >= patience:
                stopping_epoch = epoch
                break

    if early_stopping:
        model.W = [weights.copy() for weights in best_weights]
        model.b = [bias.copy() for bias in best_biases]
        if best_epoch == 0:
            best_epoch = 1

    return {
        "training_loss": training_loss_history,
        "validation_loss": validation_loss_history,
        "best_epoch": best_epoch,
        "stopping_epoch": stopping_epoch,
        "epochs_completed": len(training_loss_history),
    }


def train_without_early_stopping(model, X_train, y_train_one_hot, y_train_int,
                                 X_val, y_val_int, learning_rate, batch_size,
                                 max_epochs, seed=42):
    return mini_batch_train(
        model=model,
        X_train=X_train,
        y_train_one_hot=y_train_one_hot,
        y_train_int=y_train_int,
        X_val=X_val,
        y_val_int=y_val_int,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_epochs=max_epochs,
        seed=seed,
        early_stopping=False,
    )


def train_with_early_stopping(model, X_train, y_train_one_hot, y_train_int,
                              X_val, y_val_int, learning_rate, batch_size,
                              max_epochs, seed=42, patience=8, min_delta=1e-4):
    return mini_batch_train(
        model=model,
        X_train=X_train,
        y_train_one_hot=y_train_one_hot,
        y_train_int=y_train_int,
        X_val=X_val,
        y_val_int=y_val_int,
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_epochs=max_epochs,
        seed=seed,
        early_stopping=True,
        patience=patience,
        min_delta=min_delta,
    )


def confusion_matrix_numpy(true_labels, predicted_labels, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_label, predicted_label in zip(true_labels, predicted_labels):
        matrix[int(true_label), int(predicted_label)] += 1
    return matrix


os.makedirs("results", exist_ok=True)

print("\nPreprocessing verification:")
print("Train mean shape:", feature_mean.shape)
print("Train shape:", X_train_std.shape)
print("Validation shape:", X_val_std.shape)
print("Test shape:", X_test_std.shape)
print("Class mapping:", class_to_index)


# Manageable subset covering 1/2 hidden layers, several neuron counts,
# both learning rates, and all three requested batch sizes.
hyperparameter_configurations = [
    {"n_hidden_layers": 1, "neurons": 32, "learning_rate": 0.01, "batch_size": 16},
    {"n_hidden_layers": 1, "neurons": 64, "learning_rate": 0.001, "batch_size": 32},
    {"n_hidden_layers": 1, "neurons": 128, "learning_rate": 0.01, "batch_size": 64},
    {"n_hidden_layers": 2, "neurons": 32, "learning_rate": 0.001, "batch_size": 16},
    {"n_hidden_layers": 2, "neurons": 64, "learning_rate": 0.01, "batch_size": 32},
    {"n_hidden_layers": 2, "neurons": 128, "learning_rate": 0.001, "batch_size": 64},
]

TUNING_SEED = 42
TUNING_MAX_EPOCHS = 50
experiment_results = []

print("\nRunning hyperparameter experiments (test data is not used):")
for configuration in hyperparameter_configurations:
    model = NeuralNetwork(
        input_dim=57,
        num_classes=10,
        n_hidden_layers=configuration["n_hidden_layers"],
        m=configuration["neurons"],
        seed=TUNING_SEED,
    )
    history = train_without_early_stopping(
        model=model,
        X_train=X_train_std,
        y_train_one_hot=y_train_one_hot,
        y_train_int=y_train_int,
        X_val=X_val_std,
        y_val_int=y_val_int,
        learning_rate=configuration["learning_rate"],
        batch_size=configuration["batch_size"],
        max_epochs=TUNING_MAX_EPOCHS,
        seed=TUNING_SEED,
    )

    val_predictions = predict(model, X_val_std)
    val_accuracy = accuracy_score_numpy(y_val_int, val_predictions)
    val_targets = one_hot_encode(y_val_int, 10)
    val_loss = categorical_cross_entropy(model.feed_forward(X_val_std), val_targets)

    result = dict(configuration)
    result["validation_accuracy"] = val_accuracy
    result["validation_loss"] = val_loss
    experiment_results.append(result)
    print(
        f"Hidden={configuration['n_hidden_layers']} "
        f"Neurons={configuration['neurons']} "
        f"LR={configuration['learning_rate']} "
        f"Batch={configuration['batch_size']} "
        f"ValLoss={val_loss:.6f} ValAccuracy={val_accuracy:.4f}"
    )

experiment_results.sort(
    key=lambda row: (-row["validation_accuracy"], row["validation_loss"])
)
selected_configuration = experiment_results[0]

with open("results/hyperparameter_experiment_results.csv", "w", newline="", encoding="utf-8") as csv_file:
    fieldnames = [
        "n_hidden_layers", "neurons", "learning_rate", "batch_size",
        "validation_accuracy", "validation_loss"
    ]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    for result in experiment_results:
        writer.writerow(result)

print("\nHyperparameter experiment summary:")
print("Hidden Layers | Neurons | Learning Rate | Batch Size | Validation Loss | Validation Accuracy")
for result in experiment_results:
    print(
        f"{result['n_hidden_layers']:13d} | {result['neurons']:7d} | "
        f"{result['learning_rate']:13.3f} | {result['batch_size']:10d} | "
        f"{result['validation_loss']:15.6f} | {result['validation_accuracy']:20.4f}"
    )
print("\nSelected configuration:", selected_configuration)


SELECTED_SEED = TUNING_SEED
MAX_EPOCHS = TUNING_MAX_EPOCHS


# Fair comparison: identical architecture, seed, learning rate, batch size, and epoch limit.
fixed_model = NeuralNetwork(
    input_dim=57,
    num_classes=10,
    n_hidden_layers=selected_configuration["n_hidden_layers"],
    m=selected_configuration["neurons"],
    seed=SELECTED_SEED,
)
fixed_history = train_without_early_stopping(
    model=fixed_model,
    X_train=X_train_std,
    y_train_one_hot=y_train_one_hot,
    y_train_int=y_train_int,
    X_val=X_val_std,
    y_val_int=y_val_int,
    learning_rate=selected_configuration["learning_rate"],
    batch_size=selected_configuration["batch_size"],
    max_epochs=MAX_EPOCHS,
    seed=SELECTED_SEED,
)

plt.figure(figsize=(9, 6))
epochs_fixed = np.arange(1, fixed_history["epochs_completed"] + 1)
plt.plot(epochs_fixed, fixed_history["training_loss"], label="Training loss")
plt.plot(epochs_fixed, fixed_history["validation_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Categorical cross-entropy loss")
plt.title("Training and Validation Loss Without Early Stopping")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/training_without_early_stopping.png", dpi=180)
plt.close()


early_model = NeuralNetwork(
    input_dim=57,
    num_classes=10,
    n_hidden_layers=selected_configuration["n_hidden_layers"],
    m=selected_configuration["neurons"],
    seed=SELECTED_SEED,
)
early_history = train_with_early_stopping(
    model=early_model,
    X_train=X_train_std,
    y_train_one_hot=y_train_one_hot,
    y_train_int=y_train_int,
    X_val=X_val_std,
    y_val_int=y_val_int,
    learning_rate=selected_configuration["learning_rate"],
    batch_size=selected_configuration["batch_size"],
    max_epochs=MAX_EPOCHS,
    seed=SELECTED_SEED,
    patience=2,
    min_delta=1e-3,
)

plt.figure(figsize=(9, 6))
epochs_early = np.arange(1, early_history["epochs_completed"] + 1)
plt.plot(epochs_early, early_history["training_loss"], label="Training loss")
plt.plot(epochs_early, early_history["validation_loss"], label="Validation loss")
plt.axvline(
    early_history["stopping_epoch"],
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=f"Stopping epoch {early_history['stopping_epoch']}",
)
plt.scatter(
    early_history["best_epoch"],
    early_history["validation_loss"][early_history["best_epoch"] - 1],
    color="green",
    zorder=5,
    label=f"Best epoch {early_history['best_epoch']}",
)
plt.xlabel("Epoch")
plt.ylabel("Categorical cross-entropy loss")
plt.title("Training and Validation Loss With Early Stopping")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("results/training_with_early_stopping.png", dpi=180)
plt.close()

print("\nEarly stopping summary:")
print("Stopping epoch:", early_history["stopping_epoch"])
print("Best epoch:", early_history["best_epoch"])
print("Epochs completed:", early_history["epochs_completed"])

# A large min_delta makes the next two epochs count as no improvement,
# providing a direct check that exhausted patience stops training and restores weights.
patience_check_model = NeuralNetwork(
    input_dim=57,
    num_classes=10,
    n_hidden_layers=selected_configuration["n_hidden_layers"],
    m=selected_configuration["neurons"],
    seed=SELECTED_SEED,
)
patience_check_history = train_with_early_stopping(
    model=patience_check_model,
    X_train=X_train_std,
    y_train_one_hot=y_train_one_hot,
    y_train_int=y_train_int,
    X_val=X_val_std,
    y_val_int=y_val_int,
    learning_rate=selected_configuration["learning_rate"],
    batch_size=selected_configuration["batch_size"],
    max_epochs=MAX_EPOCHS,
    seed=SELECTED_SEED,
    patience=2,
    min_delta=100.0,
)
print(
    "Patience-exhaustion check:",
    f"stopped at epoch {patience_check_history['stopping_epoch']}",
    f"after {patience_check_history['epochs_completed']} epochs completed",
)

# This is intentionally left blank because no Lab 4 result was found in this project.
LAB4_TEST_ACCURACY = None  # Enter the actual Lab 4 test accuracy here if available.


# The test set is evaluated only now, after tuning and model selection.
test_probabilities = early_model.feed_forward(X_test_std)
test_predictions = np.argmax(test_probabilities, axis=1)
test_accuracy = accuracy_score_numpy(y_test_int, test_predictions)
test_correct = int(np.sum(test_predictions == y_test_int))
test_total = int(y_test_int.shape[0])
test_matrix = confusion_matrix_numpy(y_test_int, test_predictions, num_classes=10)

probability_sums = np.sum(test_probabilities, axis=1)
print("\nFinal test evaluation:")
print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Correct predictions: {test_correct}")
print(f"Total test samples: {test_total}")
print(f"Probability sum range: {np.min(probability_sums):.8f} to {np.max(probability_sums):.8f}")
print("Confusion matrix:\n", test_matrix)

print("\nLab 4 and Neural Network comparison:")
lab4_display = "Not found - enter LAB4_TEST_ACCURACY" if LAB4_TEST_ACCURACY is None else f"{LAB4_TEST_ACCURACY:.4f}"
print("Method | Test Accuracy")
print(f"Neural Network | {test_accuracy:.4f}")
print(f"Lab 4 Softmax Regression | {lab4_display}")

if LAB4_TEST_ACCURACY is None:
    print("Factual summary: The actual Lab 4 result is not available in this project; no comparison number was invented.")
else:
    difference = test_accuracy - LAB4_TEST_ACCURACY
    print(
        f"Factual summary: Neural network test accuracy differs from Lab 4 softmax regression "
        f"by {difference:+.4f} (Neural Network minus Lab 4)."
    )

with open("results/final_evaluation.txt", "w", encoding="utf-8") as output_file:
    output_file.write("GTZAN Neural Network Final Evaluation\n")
    output_file.write(f"Selected hidden layers: {selected_configuration['n_hidden_layers']}\n")
    output_file.write(f"Selected neurons per hidden layer: {selected_configuration['neurons']}\n")
    output_file.write(f"Selected learning rate: {selected_configuration['learning_rate']}\n")
    output_file.write(f"Selected batch size: {selected_configuration['batch_size']}\n")
    output_file.write(f"Initialization seed: {SELECTED_SEED}\n")
    output_file.write(f"Maximum epochs: {MAX_EPOCHS}\n")
    output_file.write(f"Stopping epoch: {early_history['stopping_epoch']}\n")
    output_file.write(f"Best epoch: {early_history['best_epoch']}\n")
    output_file.write(f"Epochs completed: {early_history['epochs_completed']}\n")
    output_file.write(f"Test accuracy: {test_accuracy:.6f}\n")
    output_file.write(f"Correct predictions: {test_correct}\n")
    output_file.write(f"Total test samples: {test_total}\n")
    output_file.write(f"Lab 4 test accuracy: {LAB4_TEST_ACCURACY if LAB4_TEST_ACCURACY is not None else 'NOT FOUND'}\n")
    output_file.write("Confusion matrix:\n")
    np.savetxt(output_file, test_matrix, fmt="%d")

print("\nGenerated files:")
print("results/training_without_early_stopping.png")
print("results/training_with_early_stopping.png")
print("results/hyperparameter_experiment_results.csv")
print("results/final_evaluation.txt")