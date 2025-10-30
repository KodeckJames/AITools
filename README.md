# AI Tools Assignment: Mastering the AI Toolkit 🛠️🧠

## Project Overview

This repository contains the complete implementation of the AI Tools Assignment, demonstrating proficiency in various AI frameworks and their real-world applications.

## Team Members

- [Member 1 Name]
- [Member 2 Name]
- [Member 3 Name]
- [Member 4 Name] (optional)
- [Member 5 Name] (optional)

## Project Structure

```
AITools/
├── task1_iris_classification/      # Scikit-learn Decision Tree
├── task2_mnist_cnn/                # TensorFlow/PyTorch CNN
├── task3_nlp_spacy/                # spaCy NER & Sentiment Analysis
├── ethics_and_debugging/           # Ethics analysis & debugging challenge
├── bonus_streamlit_app/            # Bonus: Web deployment
├── reports/                        # PDF reports and documentation
└── README.md                       # This file
```

## Installation & Setup

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git

### Quick Start

1. **Clone the repository:**

```bash
git clone <your-repo-url>
cd AITools
```

2. **Create a virtual environment:**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**

```bash
pip install -r requirements.txt
```

4. **Download spaCy language model:**

```bash
python -m spacy download en_core_web_sm
```

## Tasks Overview

### Task 1: Classical ML with Scikit-learn (Iris Classification)

- **Dataset:** Iris Species Dataset
- **Objective:** Train a decision tree classifier
- **Metrics:** Accuracy, Precision, Recall
- **Location:** `task1_iris_classification/`

**Run:**

```bash
jupyter notebook task1_iris_classification/iris_classification.ipynb
```

### Task 2: Deep Learning with TensorFlow (MNIST CNN)

- **Dataset:** MNIST Handwritten Digits
- **Objective:** Build CNN with >95% accuracy
- **Features:** Model visualization, predictions display
- **Location:** `task2_mnist_cnn/`

**Run:**

```bash
jupyter notebook task2_mnist_cnn/mnist_cnn.ipynb
```

### Task 3: NLP with spaCy (Amazon Reviews Analysis)

- **Dataset:** Amazon Product Reviews
- **Objective:** NER extraction and sentiment analysis
- **Tasks:** Extract product names/brands, analyze sentiment
- **Location:** `task3_nlp_spacy/`

**Run:**

```bash
jupyter notebook task3_nlp_spacy/nlp_analysis.ipynb
```

### Ethics & Optimization

- **Ethical considerations** for AI models
- **Debugging challenge** with TensorFlow code
- **Location:** `ethics_and_debugging/`

### Bonus: Streamlit Web App

- **Interactive MNIST classifier** deployed as web app
- **Location:** `bonus_streamlit_app/`

**Run locally:**

```bash
streamlit run bonus_streamlit_app/app.py
```

## Key Technologies

- **Scikit-learn:** Classical machine learning
- **TensorFlow/Keras:** Deep learning and CNN
- **spaCy:** Natural language processing
- **Pandas/NumPy:** Data manipulation
- **Matplotlib/Seaborn:** Visualization
- **Streamlit:** Web deployment (bonus)

## Results Summary

### Task 1: Iris Classification

- Accuracy: [To be filled]
- Precision: [To be filled]
- Recall: [To be filled]

### Task 2: MNIST CNN

- Test Accuracy: [>95% target]
- Training Time: [To be filled]
- Model Architecture: [CNN details]

### Task 3: NLP Analysis

- Entities Extracted: [Number]
- Sentiment Accuracy: [To be filled]

## Ethical Considerations

Our analysis addresses:

- Potential biases in MNIST and Amazon Reviews datasets
- Mitigation strategies using TensorFlow Fairness Indicators
- Responsible AI development practices

See `reports/ethical_analysis.md` for detailed discussion.

## Submission Components

- ✅ **Code:** Well-commented Jupyter notebooks and scripts
- ✅ **Report:** PDF with theoretical answers, screenshots, and ethical reflection
- ✅ **Presentation:** 3-minute video explanation (all team members)
- ✅ **Deployment:** Bonus Streamlit app with live demo

## Resources & References

- [TensorFlow Documentation](https://www.tensorflow.org/api_docs)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [spaCy Documentation](https://spacy.io/api)
- [Kaggle Datasets](https://www.kaggle.com/datasets)

## License

This project is created for educational purposes as part of an AI Tools course assignment.

## Contact

For questions or collaboration, please contact [your-email@example.com]

---

**Last Updated:** October 30, 2025
