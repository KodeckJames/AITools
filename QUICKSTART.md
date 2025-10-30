# Quick Start Guide 🚀

Get started with the AI Tools Assignment in 5 minutes!

## ⚡ Fast Track Setup

```bash
# 1. Navigate to project
cd c:\Projects\AITools

# 2. Create virtual environment
python -m venv venv

# 3. Activate (Windows)
venv\Scripts\activate

# 4. Install packages
pip install -r requirements.txt

# 5. Download spaCy model
python -m spacy download en_core_web_sm

# 6. Launch Jupyter
jupyter notebook
```

## 📁 Project Structure at a Glance

```
AITools/
├── 📊 task1_iris_classification/     → Scikit-learn Decision Tree
├── 🧠 task2_mnist_cnn/               → TensorFlow CNN (Main)
├── 💬 task3_nlp_spacy/               → spaCy NER & Sentiment
├── ⚖️ ethics_and_debugging/          → Ethics + Bug Fixes
├── 🌐 bonus_streamlit_app/           → Web Deployment
├── 📝 reports/                       → Report Template
└── 📖 README.md                      → Full Documentation
```

## ✅ Task Checklist

### Part 1: Theory (30%)

- [ ] Read AI tools documentation
- [ ] Answer theoretical questions
- [ ] Document in report

### Part 2: Practical (50%)

- [ ] **Task 1**: Train decision tree on Iris dataset
- [ ] **Task 2**: Build CNN for MNIST (>95% accuracy)
- [ ] **Task 3**: Perform NER and sentiment analysis
- [ ] Run all notebooks successfully

### Part 3: Ethics (10%)

- [ ] Identify biases in MNIST model
- [ ] Identify biases in NLP model
- [ ] Propose mitigation strategies
- [ ] Debug buggy TensorFlow script

### Bonus (10%)

- [ ] Deploy Streamlit web app
- [ ] Test with sample images
- [ ] Take screenshots
- [ ] Get demo link

### Submission

- [ ] Push code to GitHub
- [ ] Complete PDF report
- [ ] Record 3-minute video
- [ ] All team members participate
- [ ] Submit on time

## 🎯 Quick Commands

### Run Task 1

```bash
jupyter notebook task1_iris_classification/iris_classification.ipynb
```

### Run Task 2

```bash
jupyter notebook task2_mnist_cnn/mnist_cnn.ipynb
```

### Run Task 3

```bash
jupyter notebook task3_nlp_spacy/nlp_analysis.ipynb
```

### Run Buggy Script

```bash
cd ethics_and_debugging
python buggy_mnist_script.py  # Should show errors
python fixed_mnist_script.py  # Should work
```

### Launch Web App

```bash
cd bonus_streamlit_app
streamlit run app.py
```

## 📊 Expected Results

| Task   | Metric     | Target    | Time   |
| ------ | ---------- | --------- | ------ |
| Task 1 | Accuracy   | >90%      | 5 min  |
| Task 2 | Accuracy   | >95%      | 20 min |
| Task 3 | Entities   | Extracted | 5 min  |
| Debug  | Bugs Fixed | 14+       | 15 min |
| Bonus  | Deployed   | ✅        | 10 min |

## 🐛 Quick Troubleshooting

### Package Installation Issues

```bash
pip install --upgrade pip
pip install -r requirements.txt --no-cache-dir
```

### GPU Not Working

```bash
# Check GPU
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# Use CPU version if needed
pip install tensorflow-cpu
```

### spaCy Model Error

```bash
python -m spacy download en_core_web_sm --force
```

### Jupyter Not Starting

```bash
pip install --upgrade jupyter
python -m notebook
```

## 💡 Pro Tips

1. **Start with Task 1** - It's the easiest and builds confidence
2. **Use Google Colab** - If your PC is slow (free GPU!)
3. **Commit often** - `git add . && git commit -m "Task X completed"`
4. **Read error messages** - They usually tell you what's wrong
5. **Check shapes** - Most TensorFlow errors are shape mismatches
6. **Save models** - So you don't have to retrain
7. **Take screenshots** - You'll need them for the report
8. **Document as you go** - Don't wait until the end

## 📚 Essential Resources

- [Scikit-learn Docs](https://scikit-learn.org/stable/)
- [TensorFlow Guide](https://www.tensorflow.org/guide)
- [spaCy 101](https://spacy.io/usage/spacy-101)
- [Streamlit Docs](https://docs.streamlit.io)

## 🆘 Need Help?

1. Check `SETUP.md` for detailed instructions
2. Read error messages carefully
3. Google the error (Stack Overflow is your friend)
4. Check task README files
5. Review assignment requirements
6. Ask in course forum

## 🎓 Grading Breakdown

| Component    | Weight | Status |
| ------------ | ------ | ------ |
| Theory       | 30%    | ⬜     |
| Practical    | 40%    | ⬜     |
| Ethics       | 15%    | ⬜     |
| Presentation | 15%    | ⬜     |
| **Bonus**    | +10%   | ⬜     |

## ⏱️ Time Estimate

- Setup: 15 minutes
- Task 1: 1 hour
- Task 2: 2 hours
- Task 3: 1.5 hours
- Ethics: 1 hour
- Bonus: 30 minutes
- Report: 2 hours
- Video: 1 hour
- **Total: ~9 hours**

## 📹 Video Presentation Tips

1. **Structure** (3 minutes total):

   - Intro: 20 sec
   - Demo each task: 30 sec each
   - Ethics: 30 sec
   - Conclusion: 20 sec

2. **What to Show**:

   - Live demo of running code
   - Show results and accuracy
   - Show Streamlit app
   - Explain one ethical issue
   - Team member introductions

3. **Tools**:
   - OBS Studio (free screen recorder)
   - Zoom recording
   - Loom
   - Phone camera (if presenting slides)

## 🚀 Ready to Start?

```bash
# Let's go! 🎉
jupyter notebook

# Open task1_iris_classification/iris_classification.ipynb
# Click: Cell → Run All
# Watch the magic happen! ✨
```

## 📞 Contact

- **Issues?** Check SETUP.md
- **Questions?** Ask in forum
- **Bugs?** Check ethics_and_debugging folder (it's a feature! 😄)

---

**Remember**: This is a learning exercise. Don't stress about perfect results. Focus on understanding the concepts and documenting your learning process!

**Good luck! You've got this! 💪**

---

**Quick Reference Card** (Print/Save):

```
Activate venv:        venv\Scripts\activate
Launch Jupyter:       jupyter notebook
Run Streamlit:        streamlit run bonus_streamlit_app/app.py
Check GPU:            python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
Git commit:           git add . && git commit -m "message" && git push
Help:                 See SETUP.md
```
