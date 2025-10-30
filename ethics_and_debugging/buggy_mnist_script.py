"""
BUGGY TENSORFLOW SCRIPT - DEBUGGING CHALLENGE
==============================================

This script contains intentional errors for educational purposes.
Your task is to identify and fix all the bugs.

Assignment: Debug this TensorFlow script that trains a CNN on MNIST dataset.

The script has the following types of errors:
1. Dimension mismatches
2. Incorrect loss functions
3. Data preprocessing issues
4. Model architecture problems
5. Training configuration errors

INSTRUCTIONS:
-------------
1. Read through the code carefully
2. Identify all bugs (there are 10+ bugs)
3. Fix each bug and document what was wrong
4. Run the corrected script to verify it works
5. Compare your fixes with the solution file

Expected behavior after fixes:
- Script should run without errors
- Model should achieve >90% accuracy on MNIST
- Training should complete in reasonable time

Good luck! 🐛🔧
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("Starting buggy MNIST CNN training...\n")

# ==========================================
# BUG 1: Data Loading
# ==========================================
from tensorflow.keras.datasets import mnist

# Load MNIST data
(X_train, y_train), (X_test, y_test) = mnist.load_data()

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# ==========================================
# BUG 2: Data Preprocessing
# ==========================================
# Normalize pixel values (WRONG RANGE!)
X_train = X_train / 256.0  # BUG: Should be 255.0
X_test = X_test / 256.0

# Reshape for CNN (MISSING CHANNEL DIMENSION!)
# BUG: Should reshape to (samples, 28, 28, 1)
X_train_reshaped = X_train.reshape(-1, 28, 28)
X_test_reshaped = X_test.reshape(-1, 28, 28)

# ==========================================
# BUG 3: Label Encoding
# ==========================================
# Convert labels to one-hot encoding (WRONG NUMBER OF CLASSES!)
from tensorflow.keras.utils import to_categorical

# BUG: MNIST has 10 classes (0-9), not 9
y_train_cat = to_categorical(y_train, 9)
y_test_cat = to_categorical(y_test, 9)

print(f"Training labels shape: {y_train_cat.shape}")

# ==========================================
# BUG 4: Model Architecture
# ==========================================
model = keras.Sequential(
    [
        # First Conv Block (WRONG INPUT SHAPE!)
        # BUG: Input shape should be (28, 28, 1) not (28, 28)
        layers.Conv2D(32, (3, 3), activation="relu", input_shape=(28, 28)),
        layers.MaxPooling2D((2, 2)),
        # Second Conv Block (INCOMPATIBLE KERNEL SIZE!)
        # BUG: 5x5 kernel is too large after pooling
        layers.Conv2D(64, (5, 5), activation="relu"),
        layers.MaxPooling2D((2, 2)),
        # Flatten and Dense layers
        layers.Flatten(),
        # BUG: Dense layer with incompatible output
        layers.Dense(128, activation="relu"),
        # Output layer (WRONG NUMBER OF UNITS!)
        # BUG: Should be 10 units for 10 classes
        layers.Dense(9, activation="softmax"),
    ]
)

# ==========================================
# BUG 5: Model Compilation
# ==========================================
# BUG: Wrong loss function for multi-class classification
# Should be 'categorical_crossentropy' not 'binary_crossentropy'
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",  # WRONG LOSS FUNCTION!
    metrics=["accuracy"],
)

print("\nModel architecture:")
model.summary()

# ==========================================
# BUG 6: Training Configuration
# ==========================================
# BUG: Validation split is too large (should be 0.1-0.2)
# Also, epochs is too few for good performance
history = model.fit(
    X_train_reshaped,
    y_train_cat,
    epochs=2,  # BUG: Too few epochs
    batch_size=32,
    validation_split=0.5,  # BUG: 50% validation is too much
    verbose=1,
)

# ==========================================
# BUG 7: Model Evaluation
# ==========================================
# BUG: Using wrong data shapes for evaluation
test_loss, test_acc = model.evaluate(X_test, y_test_cat)  # Should use X_test_reshaped

print(f"\nTest accuracy: {test_acc:.4f}")

# ==========================================
# BUG 8: Predictions
# ==========================================
# BUG: Predicting on wrong data format
predictions = model.predict(X_test[:5])  # Should use X_test_reshaped

# BUG: Using wrong axis for argmax
predicted_classes = np.argmax(predictions, axis=0)  # Should be axis=1

print(f"\nFirst 5 predictions: {predicted_classes}")
print(f"Actual labels: {y_test[:5]}")

# ==========================================
# BUG 9: Visualization
# ==========================================
# Plot training history (WRONG KEY!)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
# BUG: Key should be 'accuracy' not 'acc'
plt.plot(history.history["acc"])  # WRONG KEY
plt.plot(history.history["val_acc"])  # WRONG KEY
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"])

plt.tight_layout()
plt.savefig("training_history_buggy.png")
print("\nTraining history saved as 'training_history_buggy.png'")

# ==========================================
# BUG 10: Confusion Matrix
# ==========================================
from sklearn.metrics import confusion_matrix
import seaborn as sns

# BUG: Using wrong data for predictions
y_pred = model.predict(X_test)  # Should use X_test_reshaped
y_pred_classes = np.argmax(y_pred, axis=1)

# BUG: y_test_cat is one-hot encoded, need to convert back
cm = confusion_matrix(y_test_cat, y_pred_classes)  # Should use y_test

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.savefig("confusion_matrix_buggy.png")
print("Confusion matrix saved as 'confusion_matrix_buggy.png'")

print("\n" + "=" * 60)
print("SCRIPT COMPLETED (WITH BUGS!)")
print("=" * 60)
print("\nIf you see errors, congratulations! You found the bugs.")
print("Now fix them and run the corrected version.")
print("=" * 60)
