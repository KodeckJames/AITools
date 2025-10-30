# Setup Guide - AI Tools Assignment

This guide will help you set up the complete development environment for the AI Tools Assignment.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git
- 4GB+ RAM
- 2GB+ free disk space

## Step-by-Step Setup

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd AITools
```

### 2. Create Virtual Environment

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

**Mac/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` in your terminal prompt.

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This will install all necessary packages including:

- NumPy, Pandas, Matplotlib, Seaborn
- Scikit-learn
- TensorFlow/Keras
- spaCy
- Streamlit
- Jupyter

**Installation time:** 5-10 minutes (depending on your internet speed)

### 4. Download spaCy Language Model

```bash
python -m spacy download en_core_web_sm
```

This downloads the English language model for spaCy (about 12MB).

### 5. Verify Installation

Run this verification script:

```bash
python -c "import tensorflow as tf; import sklearn; import spacy; import streamlit; print('✅ All packages installed successfully!')"
```

You should see: `✅ All packages installed successfully!`

### 6. Launch Jupyter Notebook

```bash
jupyter notebook
```

This will open Jupyter in your browser. Navigate to the task folders to run the notebooks.

### 7. Test Streamlit App (Bonus)

```bash
cd bonus_streamlit_app
streamlit run app.py
```

The app should open at `http://localhost:8501`

## Running Individual Tasks

### Task 1: Iris Classification

```bash
jupyter notebook task1_iris_classification/iris_classification.ipynb
```

Run all cells sequentially (Cell → Run All)

### Task 2: MNIST CNN

```bash
jupyter notebook task2_mnist_cnn/mnist_cnn.ipynb
```

**Note:** Training may take 10-30 minutes depending on your hardware.

### Task 3: NLP with spaCy

```bash
jupyter notebook task3_nlp_spacy/nlp_analysis.ipynb
```

### Ethics & Debugging

**Run the buggy script:**

```bash
cd ethics_and_debugging
python buggy_mnist_script.py
```

This should produce errors. Your task is to identify and fix them.

**Run the fixed script:**

```bash
python fixed_mnist_script.py
```

This should run successfully with >90% accuracy.

### Bonus: Streamlit App

```bash
cd bonus_streamlit_app
streamlit run app.py
```

## Troubleshooting

### Issue: TensorFlow Installation Fails

**Solution for Windows:**

```bash
pip install tensorflow-cpu
```

**Solution for Mac with Apple Silicon:**

```bash
pip install tensorflow-macos
pip install tensorflow-metal
```

### Issue: spaCy Model Download Fails

**Alternative method:**

```bash
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.6.0/en_core_web_sm-3.6.0-py3-none-any.whl
```

### Issue: Jupyter Notebook Won't Start

**Solution:**

```bash
pip install --upgrade jupyter notebook
python -m notebook
```

### Issue: Out of Memory During Training

**Solutions:**

- Reduce batch size in the notebooks
- Use fewer training samples
- Close other applications
- Use Google Colab (free GPU)

### Issue: Import Errors

**Solution:**

```bash
pip install --upgrade -r requirements.txt
```

### Issue: GPU Not Detected

**Check GPU availability:**

```bash
python -c "import tensorflow as tf; print('GPU Available:', tf.config.list_physical_devices('GPU'))"
```

**For NVIDIA GPUs**, install CUDA toolkit and cuDNN (see TensorFlow GPU guide).

## Using Google Colab (Alternative)

If you have limited local resources, use Google Colab:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. Upload notebooks from each task folder
3. Install packages in the first cell:
   ```python
   !pip install spacy
   !python -m spacy download en_core_web_sm
   ```
4. Upload data files if needed
5. Enable GPU: Runtime → Change runtime type → GPU

## Development Tools

### Recommended IDE/Editors

1. **VS Code** (Recommended)

   - Install Python extension
   - Install Jupyter extension
   - Integrated terminal

2. **PyCharm**

   - Professional: Built-in Jupyter support
   - Community: Use Jupyter plugin

3. **Jupyter Lab**
   ```bash
   pip install jupyterlab
   jupyter lab
   ```

### Useful Extensions (VS Code)

- Python (Microsoft)
- Jupyter (Microsoft)
- Pylance
- autoDocstring
- Better Comments

## Project Structure

```
AITools/
├── task1_iris_classification/
│   └── iris_classification.ipynb
├── task2_mnist_cnn/
│   └── mnist_cnn.ipynb
├── task3_nlp_spacy/
│   └── nlp_analysis.ipynb
├── ethics_and_debugging/
│   ├── ethical_analysis.md
│   ├── buggy_mnist_script.py
│   └── fixed_mnist_script.py
├── bonus_streamlit_app/
│   ├── app.py
│   └── README.md
├── reports/
│   └── assignment_report_template.md
├── requirements.txt
├── README.md
└── SETUP.md (this file)
```

## Git Workflow

### Initial Setup

```bash
git init
git add .
git commit -m "Initial commit: AI Tools Assignment setup"
git remote add origin <your-repo-url>
git push -u origin main
```

### Regular Commits

```bash
git add .
git commit -m "Completed Task 1: Iris classification"
git push
```

### Recommended Commit Messages

- "Task 1: Implemented iris classification with decision tree"
- "Task 2: Built CNN model achieving 98% accuracy"
- "Task 3: Added NER and sentiment analysis"
- "Ethics: Completed bias analysis and debugging challenge"
- "Bonus: Deployed Streamlit web application"
- "Docs: Updated README with results"

## Performance Optimization

### Speed Up Training

1. **Use GPU** (if available)
2. **Reduce batch size** (if memory issues)
3. **Use fewer epochs** for testing
4. **Enable mixed precision** training:
   ```python
   from tensorflow.keras import mixed_precision
   policy = mixed_precision.Policy('mixed_float16')
   mixed_precision.set_global_policy(policy)
   ```

### Reduce Memory Usage

1. Load data in batches
2. Delete large variables after use:
   ```python
   del large_variable
   import gc
   gc.collect()
   ```
3. Use generators for data loading

## Data Management

### Download Datasets

Most datasets are automatically downloaded:

- **Iris**: Included in scikit-learn
- **MNIST**: Automatically downloaded by TensorFlow
- **Amazon Reviews**: Sample data included in notebook

### Custom Datasets

Place custom datasets in respective task folders:

```
task3_nlp_spacy/data/amazon_reviews.csv
```

## Testing Your Setup

Run this comprehensive test:

```bash
python << EOF
import sys
print(f"Python version: {sys.version}")

import numpy as np
print(f"NumPy version: {np.__version__}")

import pandas as pd
print(f"Pandas version: {pd.__version__}")

import sklearn
print(f"Scikit-learn version: {sklearn.__version__}")

import tensorflow as tf
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")

import spacy
print(f"spaCy version: {spacy.__version__}")
try:
    nlp = spacy.load('en_core_web_sm')
    print(f"spaCy model loaded: en_core_web_sm")
except:
    print("⚠️ spaCy model not found. Run: python -m spacy download en_core_web_sm")

import streamlit
print(f"Streamlit version: {streamlit.__version__}")

print("\n✅ All packages imported successfully!")
EOF
```

## Getting Help

### Resources

1. **Official Documentation**

   - [Scikit-learn Docs](https://scikit-learn.org/stable/)
   - [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
   - [spaCy Usage Guide](https://spacy.io/usage)
   - [Streamlit Docs](https://docs.streamlit.io)

2. **Community Support**

   - Stack Overflow
   - GitHub Issues
   - Discord/Slack channels

3. **Course Materials**
   - Lecture slides
   - Tutorial videos
   - Office hours

### Common Questions

**Q: How long does training take?**
A: Task 1: <1 min, Task 2: 10-30 min, Task 3: <5 min

**Q: Can I use PyTorch instead of TensorFlow?**
A: Yes, but you'll need to adapt the code. TensorFlow is recommended.

**Q: Do I need a GPU?**
A: Not required, but recommended for Task 2. Use Google Colab if needed.

**Q: Can I work on Windows?**
A: Yes, all tasks work on Windows, Mac, and Linux.

**Q: How do I submit my work?**
A: Push to GitHub, export report as PDF, record video presentation.

## Next Steps

1. ✅ Complete setup
2. ✅ Test all installations
3. ✅ Read assignment requirements thoroughly
4. ✅ Start with Task 1 (easiest)
5. ✅ Document your progress
6. ✅ Commit regularly to Git
7. ✅ Prepare presentation
8. ✅ Submit on time

## Contact

For technical issues:

- Check troubleshooting section above
- Search online documentation
- Ask on course forum
- Email: [instructor-email]

---

**Good luck with your assignment! 🚀**

Last Updated: October 30, 2025
