"""
FIXED TENSORFLOW SCRIPT - SOLUTION
===================================

This is the corrected version of the buggy script.
All bugs have been identified and fixed.

BUGS FIXED:
-----------
1. ✅ Normalization: Changed 256.0 to 255.0
2. ✅ Reshape: Added channel dimension (28, 28, 1)
3. ✅ One-hot encoding: Changed from 9 to 10 classes
4. ✅ Input shape: Added channel dimension to Conv2D
5. ✅ Kernel size: Reduced from 5x5 to 3x3
6. ✅ Output layer: Changed from 9 to 10 units
7. ✅ Loss function: Changed to categorical_crossentropy
8. ✅ Epochs: Increased from 2 to 10
9. ✅ Validation split: Reduced from 0.5 to 0.1
10. ✅ Evaluation: Used correctly shaped data
11. ✅ Predictions: Used reshaped data
12. ✅ Argmax: Changed axis from 0 to 1
13. ✅ History keys: Changed 'acc' to 'accuracy'
14. ✅ Confusion matrix: Used correct labels

All bugs have been documented below with explanations.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("TensorFlow version:", tf.__version__)
print("Starting corrected MNIST CNN training...\n")

# ==========================================
# FIX 1: Data Loading (No bug here, kept as is)
# ==========================================
from tensorflow.keras.datasets import mnist

(X_train, y_train), (X_test, y_test) = mnist.load_data()

print(f"Training data shape: {X_train.shape}")
print(f"Test data shape: {X_test.shape}")

# ==========================================
# FIX 2: Data Preprocessing
# ==========================================
# FIXED: Normalize pixel values correctly (0-255 -> 0-1)
# BUG WAS: Division by 256.0 instead of 255.0
X_train = X_train / 255.0  # ✅ FIXED: Correct normalization
X_test = X_test / 255.0

# FIXED: Reshape with channel dimension for CNN
# BUG WAS: Missing channel dimension
X_train_reshaped = X_train.reshape(-1, 28, 28, 1)  # ✅ FIXED: Added channel dim
X_test_reshaped = X_test.reshape(-1, 28, 28, 1)

print(f"Reshaped training data: {X_train_reshaped.shape}")
print(f"Reshaped test data: {X_test_reshaped.shape}")

# ==========================================
# FIX 3: Label Encoding
# ==========================================
# FIXED: Convert labels to one-hot encoding with correct number of classes
# BUG WAS: 9 classes instead of 10 (MNIST has digits 0-9)
from tensorflow.keras.utils import to_categorical

y_train_cat = to_categorical(y_train, 10)  # ✅ FIXED: 10 classes
y_test_cat = to_categorical(y_test, 10)

print(f"Training labels shape: {y_train_cat.shape}")

# ==========================================
# FIX 4: Model Architecture
# ==========================================
model = keras.Sequential(
    [
        # First Conv Block
        # FIXED: Added channel dimension to input_shape
        # BUG WAS: (28, 28) instead of (28, 28, 1)
        layers.Conv2D(
            32, (3, 3), activation="relu", input_shape=(28, 28, 1)
        ),  # ✅ FIXED: Correct input shape
        layers.MaxPooling2D((2, 2)),
        # Second Conv Block
        # FIXED: Reduced kernel size to 3x3
        # BUG WAS: 5x5 kernel too large for feature map size
        layers.Conv2D(64, (3, 3), activation="relu"),  # ✅ FIXED: Kernel size 3x3
        layers.MaxPooling2D((2, 2)),
        # Flatten and Dense layers
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        # Output layer
        # FIXED: 10 units for 10 classes
        # BUG WAS: 9 units instead of 10
        layers.Dense(10, activation="softmax"),  # ✅ FIXED: 10 output units
    ]
)

# ==========================================
# FIX 5: Model Compilation
# ==========================================
# FIXED: Correct loss function for multi-class classification
# BUG WAS: binary_crossentropy instead of categorical_crossentropy
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",  # ✅ FIXED: Correct loss function
    metrics=["accuracy"],
)

print("\nModel architecture:")
model.summary()

# ==========================================
# FIX 6: Training Configuration
# ==========================================
# FIXED: Reasonable epochs and validation split
# BUGS WERE: 2 epochs (too few) and 0.5 validation split (too large)
history = model.fit(
    X_train_reshaped,
    y_train_cat,
    epochs=10,  # ✅ FIXED: Increased to 10 epochs
    batch_size=128,
    validation_split=0.1,  # ✅ FIXED: Reduced to 10% validation
    verbose=1,
)

# ==========================================
# FIX 7: Model Evaluation
# ==========================================
# FIXED: Use correctly shaped data for evaluation
# BUG WAS: Using X_test instead of X_test_reshaped
test_loss, test_acc = model.evaluate(
    X_test_reshaped, y_test_cat  # ✅ FIXED: Correct data shape
)

print(f"\nTest accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"Test loss: {test_loss:.4f}")

# ==========================================
# FIX 8: Predictions
# ==========================================
# FIXED: Predict on correctly shaped data
# BUG WAS: Using X_test instead of X_test_reshaped
predictions = model.predict(X_test_reshaped[:5])  # ✅ FIXED: Correct shape

# FIXED: Use correct axis for argmax
# BUG WAS: axis=0 instead of axis=1
predicted_classes = np.argmax(predictions, axis=1)  # ✅ FIXED: axis=1

print(f"\nFirst 5 predictions: {predicted_classes}")
print(f"Actual labels: {y_test[:5]}")
print(f"Prediction probabilities shape: {predictions.shape}")

# ==========================================
# FIX 9: Visualization
# ==========================================
# FIXED: Use correct dictionary keys
# BUG WAS: 'acc' and 'val_acc' instead of 'accuracy' and 'val_accuracy'
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"])  # ✅ FIXED: Correct key
plt.plot(history.history["val_accuracy"])  # ✅ FIXED: Correct key
plt.title("Model Accuracy", fontsize=14, fontweight="bold")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"], loc="lower right")
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"])
plt.plot(history.history["val_loss"])
plt.title("Model Loss", fontsize=14, fontweight="bold")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["Train", "Validation"], loc="upper right")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_history_fixed.png", dpi=300, bbox_inches="tight")
print("\n✅ Training history saved as 'training_history_fixed.png'")

# ==========================================
# FIX 10: Confusion Matrix
# ==========================================
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# FIXED: Use correctly shaped data for predictions
# BUG WAS: Using X_test instead of X_test_reshaped
y_pred = model.predict(X_test_reshaped)  # ✅ FIXED: Correct data shape
y_pred_classes = np.argmax(y_pred, axis=1)

# FIXED: Use original labels, not one-hot encoded
# BUG WAS: Using y_test_cat instead of y_test
cm = confusion_matrix(y_test, y_pred_classes)  # ✅ FIXED: Correct labels

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues", xticklabels=range(10), yticklabels=range(10)
)
plt.title("Confusion Matrix - MNIST CNN", fontsize=14, fontweight="bold")
plt.ylabel("True Label", fontsize=12)
plt.xlabel("Predicted Label", fontsize=12)
plt.tight_layout()
plt.savefig("confusion_matrix_fixed.png", dpi=300, bbox_inches="tight")
print("✅ Confusion matrix saved as 'confusion_matrix_fixed.png'")

# ==========================================
# Additional: Classification Report
# ==========================================
print("\n📋 CLASSIFICATION REPORT:")
print("=" * 60)
print(
    classification_report(
        y_test, y_pred_classes, target_names=[str(i) for i in range(10)]
    )
)
print("=" * 60)

# ==========================================
# Summary of All Fixes
# ==========================================
print("\n" + "=" * 60)
print("✅ ALL BUGS FIXED! SCRIPT COMPLETED SUCCESSFULLY!")
print("=" * 60)
print("\n📊 SUMMARY OF FIXES:")
print("-" * 60)
print("1.  Normalization: 256.0 → 255.0")
print("2.  Reshape: Added channel dimension (28,28) → (28,28,1)")
print("3.  Classes: Changed from 9 → 10 classes")
print("4.  Input shape: Added channel dim to Conv2D")
print("5.  Kernel size: Reduced 5x5 → 3x3")
print("6.  Output layer: 9 units → 10 units")
print("7.  Loss function: binary → categorical crossentropy")
print("8.  Epochs: Increased 2 → 10")
print("9.  Validation: Reduced 0.5 → 0.1")
print("10. Evaluation: Used correct data shape")
print("11. Predictions: Used reshaped data")
print("12. Argmax: Changed axis 0 → 1")
print("13. History keys: 'acc' → 'accuracy'")
print("14. Confusion matrix: Used original labels")
print("-" * 60)
print(f"\n🎯 Final Test Accuracy: {test_acc*100:.2f}%")
print("=" * 60)

# ==========================================
# Learning Points
# ==========================================
print("\n📚 KEY LEARNING POINTS:")
print("=" * 60)
print("1. Always check data shapes throughout the pipeline")
print("2. Match loss functions to task types (binary vs multi-class)")
print("3. Verify number of classes matches output layer units")
print("4. Use appropriate validation splits (10-20% typical)")
print("5. Train for sufficient epochs while monitoring overfitting")
print("6. Check TensorFlow/Keras API documentation for correct keys")
print("7. Ensure consistency between training and inference data formats")
print("8. Use numpy operations carefully (check axis parameters)")
print("9. Normalize data correctly (0-255 → 0-1 requires /255)")
print("10. CNN inputs need channel dimension [batch, H, W, channels]")
print("=" * 60)

print("\n✅ Debugging challenge completed successfully!")
print("Compare this with the buggy version to understand all fixes.")
