# Bonus: MNIST Digit Classifier - Streamlit Web App

## Overview

This folder contains a Streamlit web application that provides an interactive interface for the MNIST digit classifier trained in Task 2.

## Features

- 📤 **Upload Images**: Upload your own handwritten digit images
- 🎲 **Sample Testing**: Test with random MNIST samples
- 📊 **Confidence Visualization**: See prediction probabilities for all digits
- 🎯 **Real-time Predictions**: Instant classification with confidence scores
- 📱 **Responsive Design**: Works on desktop and mobile browsers

## Installation

### Prerequisites

Make sure you have completed Task 2 and have the trained model available.

### Install Additional Dependencies

```bash
pip install streamlit opencv-python pillow
```

## Running the App

### Local Development

From the project root directory:

```bash
cd bonus_streamlit_app
streamlit run app.py
```

The app will automatically open in your browser at `http://localhost:8501`

### Alternative: Direct Path

```bash
streamlit run bonus_streamlit_app/app.py
```

## Usage Guide

### 1. Upload Image Mode

1. Click "Browse files" button
2. Select an image of a handwritten digit
3. View the prediction and confidence scores
4. See the probability distribution chart

**Supported Formats:** PNG, JPG, JPEG

**Best Practices:**

- Use clear, centered digits
- Black background with white digits works best (like MNIST)
- Avoid excessive noise or decorations
- Single digit per image

### 2. Sample Images Mode

1. Select "Use Sample Images" from the sidebar
2. Click "🎲 Get Random Sample" to load a random MNIST test image
3. View the prediction and compare with true label
4. See if the model classified correctly

## App Structure

```
bonus_streamlit_app/
├── app.py              # Main Streamlit application
├── README.md           # This file
└── requirements.txt    # Additional dependencies for deployment
```

## Features Breakdown

### Input Methods

- **Upload Image**: Upload custom handwritten digits
- **Use Sample Images**: Test with real MNIST data
- **Draw Digit**: (Coming soon) Draw directly in browser

### Prediction Display

- Large, clear display of predicted digit
- Color-coded confidence levels:
  - 🟢 Green: >90% confidence (High)
  - 🟠 Orange: 70-90% confidence (Medium)
  - 🔴 Red: <70% confidence (Low)

### Visualization

- Bar chart showing confidence for all 10 digits
- Highlighted prediction
- Detailed probability table (expandable)

### Model Information

- Architecture details
- Input requirements
- Performance metrics
- Use case examples

## Deployment

### Deploy to Streamlit Cloud (Free)

1. Push your code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub repository
4. Select `bonus_streamlit_app/app.py` as the main file
5. Click "Deploy"

### Deploy to Heroku

1. Create `Procfile`:

```
web: streamlit run bonus_streamlit_app/app.py --server.port=$PORT
```

2. Create `setup.sh`:

```bash
mkdir -p ~/.streamlit/
echo "[server]
port = $PORT
enableCORS = false
headless = true
" > ~/.streamlit/config.toml
```

3. Deploy:

```bash
heroku create your-app-name
git push heroku main
```

## Customization

### Modify Appearance

Edit the CSS in `app.py`:

```python
st.markdown("""
    <style>
    /* Add your custom CSS here */
    </style>
""", unsafe_allow_html=True)
```

### Add Features

Extend the app by adding:

- Drawing canvas using `streamlit-drawable-canvas`
- Batch prediction for multiple images
- Model comparison (test different models)
- Export predictions to CSV
- Image preprocessing options

## Troubleshooting

### Model Not Found

If the app can't find the pre-trained model:

1. Ensure you've completed Task 2
2. Check the model path in `app.py` (line 67)
3. The app will train a simple model as fallback

### Image Processing Issues

If uploaded images aren't recognized:

1. Ensure the digit is clearly visible
2. Try inverting colors (white on black)
3. Crop image to focus on the digit
4. Use higher contrast images

### Performance Issues

If the app is slow:

1. Use smaller images (will be resized anyway)
2. Reduce model complexity if training from scratch
3. Consider using model quantization
4. Deploy on a server with more resources

## Screenshots

### Main Interface

```
+----------------------------------+
|    🔢 MNIST Digit Classifier    |
+----------------------------------+
|  Upload Image  |   Prediction    |
|                |                  |
|   [Upload]     |   Digit: 7      |
|                |   Conf: 98.5%   |
|   [Image]      |                  |
|                |   [Bar Chart]   |
+----------------------------------+
```

## Requirements

See `requirements.txt` for all dependencies:

```txt
streamlit>=1.24.0
tensorflow>=2.13.0
numpy>=1.24.0
pillow>=10.0.0
opencv-python>=4.8.0
matplotlib>=3.7.0
```

## Credits

- **MNIST Dataset**: Yann LeCun et al.
- **Framework**: TensorFlow/Keras
- **Web Framework**: Streamlit
- **Created for**: AI Tools Assignment - Bonus Task

## License

This project is created for educational purposes as part of an AI Tools course assignment.

## Contact

For questions or issues:

- Open an issue on GitHub
- Contact: [your-email@example.com]

---

**Live Demo**: [Add your deployment link here]

**Last Updated**: October 30, 2025
