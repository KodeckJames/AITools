"""
MNIST Digit Classifier - Streamlit Web App
===========================================

This Streamlit app provides an interactive web interface for the MNIST digit classifier.

Features:
- Upload handwritten digit images
- Draw digits directly in the browser
- Real-time predictions with confidence scores
- Model performance visualization
- Interactive testing

To run:
    streamlit run app.py

Requirements:
    streamlit, tensorflow, numpy, pillow, matplotlib
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
from PIL import Image
import cv2

# Page configuration
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main-header {
        font-size: 3rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #424242;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #E3F2FD;
        margin: 10px 0;
    }
    .confidence-high {
        color: #2E7D32;
        font-weight: bold;
    }
    .confidence-medium {
        color: #F57C00;
        font-weight: bold;
    }
    .confidence-low {
        color: #C62828;
        font-weight: bold;
    }
    </style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    """Load the pre-trained MNIST model"""
    try:
        # Try to load saved model
        model = keras.models.load_model("../task2_mnist_cnn/mnist_cnn_model.h5")
        return model, True
    except:
        # If model doesn't exist, create and train a simple one
        st.warning("Pre-trained model not found. Loading a simple model...")

        # Load MNIST data
        from tensorflow.keras.datasets import mnist

        (X_train, y_train), (X_test, y_test) = mnist.load_data()

        # Preprocess
        X_train = X_train.reshape(-1, 28, 28, 1) / 255.0
        X_test = X_test.reshape(-1, 28, 28, 1) / 255.0
        y_train = keras.utils.to_categorical(y_train, 10)

        # Build simple model
        model = keras.Sequential(
            [
                keras.layers.Conv2D(
                    32, (3, 3), activation="relu", input_shape=(28, 28, 1)
                ),
                keras.layers.MaxPooling2D((2, 2)),
                keras.layers.Conv2D(64, (3, 3), activation="relu"),
                keras.layers.MaxPooling2D((2, 2)),
                keras.layers.Flatten(),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.Dense(10, activation="softmax"),
            ]
        )

        model.compile(
            optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"]
        )

        # Train briefly
        with st.spinner("Training model... This may take a minute..."):
            model.fit(
                X_train[:5000],
                y_train[:5000],
                epochs=5,
                batch_size=128,
                validation_split=0.1,
                verbose=0,
            )

        return model, False


def preprocess_image(image):
    """Preprocess image for model prediction"""
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

    # Resize to 28x28
    image = cv2.resize(image, (28, 28))

    # Invert if needed (MNIST has white digits on black background)
    if image.mean() > 127:
        image = 255 - image

    # Normalize
    image = image / 255.0

    # Reshape for model
    image = image.reshape(1, 28, 28, 1)

    return image


def predict_digit(model, image):
    """Make prediction on preprocessed image"""
    prediction = model.predict(image, verbose=0)
    predicted_digit = np.argmax(prediction)
    confidence = prediction[0][predicted_digit] * 100

    return predicted_digit, confidence, prediction[0]


def plot_prediction_distribution(probabilities):
    """Create a bar plot of prediction probabilities"""
    fig, ax = plt.subplots(figsize=(10, 4))
    digits = range(10)
    colors = [
        "#FF6B6B" if i != np.argmax(probabilities) else "#4ECDC4" for i in range(10)
    ]

    ax.bar(digits, probabilities * 100, color=colors, edgecolor="black", linewidth=1.5)
    ax.set_xlabel("Digit", fontsize=12, fontweight="bold")
    ax.set_ylabel("Confidence (%)", fontsize=12, fontweight="bold")
    ax.set_title("Prediction Confidence Distribution", fontsize=14, fontweight="bold")
    ax.set_xticks(digits)
    ax.set_ylim([0, 100])
    ax.grid(axis="y", alpha=0.3)

    # Annotate the highest bar
    max_idx = np.argmax(probabilities)
    ax.annotate(
        f"{probabilities[max_idx]*100:.1f}%",
        xy=(max_idx, probabilities[max_idx] * 100),
        xytext=(0, 5),
        textcoords="offset points",
        ha="center",
        fontweight="bold",
        fontsize=11,
    )

    return fig


# Main App
def main():
    # Header
    st.markdown(
        '<h1 class="main-header">🔢 MNIST Digit Classifier</h1>', unsafe_allow_html=True
    )
    st.markdown(
        '<p class="sub-header">Upload or draw a handwritten digit for AI prediction</p>',
        unsafe_allow_html=True,
    )

    # Load model
    with st.spinner("Loading model..."):
        model, is_pretrained = load_model()

    if is_pretrained:
        st.success("✅ Pre-trained model loaded successfully!")
    else:
        st.info("ℹ️ Using a lightweight model trained on limited data.")

    # Sidebar
    st.sidebar.header("⚙️ Settings")

    input_method = st.sidebar.radio(
        "Input Method:",
        ["Upload Image", "Use Sample Images", "Draw Digit (Coming Soon)"],
    )

    st.sidebar.markdown("---")
    st.sidebar.header("📊 Model Info")
    st.sidebar.info(
        f"""
    **Architecture:** CNN
    **Input Size:** 28x28 pixels
    **Classes:** 10 (digits 0-9)
    **Framework:** TensorFlow/Keras
    """
    )

    st.sidebar.markdown("---")
    st.sidebar.header("ℹ️ Tips")
    st.sidebar.markdown(
        """
    - Use clear, centered digits
    - Black background, white digit works best
    - Try to match MNIST style
    - Avoid too much noise
    """
    )

    # Main content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📤 Input")

        if input_method == "Upload Image":
            uploaded_file = st.file_uploader(
                "Upload a digit image (PNG, JPG)", type=["png", "jpg", "jpeg"]
            )

            if uploaded_file is not None:
                # Display original image
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", use_column_width=True)

                # Convert to numpy array
                image_array = np.array(image)

                # Preprocess
                processed_image = preprocess_image(image_array)

                # Display preprocessed image
                st.subheader("Preprocessed (28x28)")
                st.image(
                    processed_image.reshape(28, 28),
                    caption="Model Input",
                    width=200,
                    clamp=True,
                )

                # Make prediction
                digit, confidence, probabilities = predict_digit(model, processed_image)

                # Store in session state for display in col2
                st.session_state.prediction = {
                    "digit": digit,
                    "confidence": confidence,
                    "probabilities": probabilities,
                }

        elif input_method == "Use Sample Images":
            st.info("Loading sample MNIST images...")

            # Load sample images
            from tensorflow.keras.datasets import mnist

            (X_train, y_train), (X_test, y_test) = mnist.load_data()

            # Random sample selection
            if st.button("🎲 Get Random Sample"):
                sample_idx = np.random.randint(0, len(X_test))
                st.session_state.sample_idx = sample_idx

            if "sample_idx" not in st.session_state:
                st.session_state.sample_idx = 0

            sample_idx = st.session_state.sample_idx

            # Display sample
            sample_image = X_test[sample_idx]
            true_label = y_test[sample_idx]

            st.image(
                sample_image,
                caption=f"Sample Image (True Label: {true_label})",
                width=200,
                clamp=True,
            )

            # Preprocess and predict
            processed = sample_image.reshape(1, 28, 28, 1) / 255.0
            digit, confidence, probabilities = predict_digit(model, processed)

            # Store prediction
            st.session_state.prediction = {
                "digit": digit,
                "confidence": confidence,
                "probabilities": probabilities,
                "true_label": true_label,
            }

        else:  # Draw Digit
            st.warning("🚧 Drawing feature coming soon! Use upload or samples for now.")

    with col2:
        st.header("🎯 Prediction")

        if "prediction" in st.session_state:
            pred = st.session_state.prediction

            # Main prediction display
            confidence_class = (
                "confidence-high"
                if pred["confidence"] > 90
                else (
                    "confidence-medium" if pred["confidence"] > 70 else "confidence-low"
                )
            )

            st.markdown(
                f"""
            <div class="prediction-box">
                <h2 style="text-align: center; margin: 0;">
                    Predicted Digit: <span style="color: #1E88E5; font-size: 3rem;">{pred['digit']}</span>
                </h2>
                <p style="text-align: center; font-size: 1.5rem;" class="{confidence_class}">
                    Confidence: {pred['confidence']:.2f}%
                </p>
            </div>
            """,
                unsafe_allow_html=True,
            )

            # Check if prediction matches true label (for samples)
            if "true_label" in pred:
                if pred["digit"] == pred["true_label"]:
                    st.success(f'✅ Correct! The digit is indeed {pred["true_label"]}')
                else:
                    st.error(f'❌ Incorrect! The actual digit was {pred["true_label"]}')

            # Confidence distribution
            st.subheader("📊 Confidence Distribution")
            fig = plot_prediction_distribution(pred["probabilities"])
            st.pyplot(fig)

            # Detailed probabilities
            with st.expander("📋 View All Probabilities"):
                prob_df = {
                    "Digit": list(range(10)),
                    "Confidence (%)": [f"{p*100:.2f}%" for p in pred["probabilities"]],
                }
                st.table(prob_df)

        else:
            st.info("👈 Upload an image or select a sample to see predictions")

    # Additional Information Section
    st.markdown("---")
    st.header("📖 About This Project")

    info_col1, info_col2, info_col3 = st.columns(3)

    with info_col1:
        st.subheader("🎓 Dataset")
        st.markdown(
            """
        **MNIST** (Modified National Institute of Standards and Technology)
        - 60,000 training images
        - 10,000 test images
        - 28×28 grayscale
        - Handwritten digits 0-9
        """
        )

    with info_col2:
        st.subheader("🧠 Model")
        st.markdown(
            """
        **Convolutional Neural Network**
        - Multiple Conv2D layers
        - MaxPooling for downsampling
        - Batch Normalization
        - Dropout for regularization
        - >95% accuracy achieved
        """
        )

    with info_col3:
        st.subheader("💡 Use Cases")
        st.markdown(
            """
        - Postal mail sorting
        - Bank check processing
        - Form digitization
        - Educational tools
        - Pattern recognition research
        """
        )

    # Footer
    st.markdown("---")
    st.markdown(
        """
    <div style="text-align: center; color: #757575; padding: 20px;">
        <p><strong>AI Tools Assignment - Task 2 Bonus</strong></p>
        <p>Built with Streamlit • TensorFlow • Python</p>
        <p>© 2025 | <a href="https://github.com" target="_blank">View on GitHub</a></p>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
