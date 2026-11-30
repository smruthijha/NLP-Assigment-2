# NLP Assignment 2: Word2Vec, LSTM and Data Augmentation

A Jupyter Notebook with two NLP tasks on a small movie review sentiment dataset: (1) a **Word2Vec + LSTM** binary sentiment classifier, and (2) an experiment measuring the effect of **random deletion data augmentation** on a TF-IDF + Logistic Regression model.

**Environment:** Google Colab / Jupyter Notebook

## Dataset

A hand-written set of **40 movie reviews**, balanced between classes:

- `1` = positive (20 reviews)
- `0` = negative (20 reviews)

Both questions use the same stratified **75% train / 25% test** split (`random_state=42`).

## Q1. Word2Vec Embeddings and LSTM Sentiment Classification

| Step | Description |
|------|-------------|
| Word2Vec training | `gensim` Word2Vec on the training reviews (50 dimensions, window 3, `min_count=1`) |
| Tokenization and padding | Keras `Tokenizer` (with `<OOV>` token) and `pad_sequences` to a fixed length of 20 |
| Embedding matrix | Maps each tokenizer word ID to its Word2Vec vector; unknown words stay as zero vectors |
| Model | Frozen `Embedding` layer, `LSTM(32)`, `Dropout(0.3)`, `Dense(1, sigmoid)` |
| Training | Adam optimizer, binary cross-entropy, 10 epochs, batch size 4, 20% validation split |
| Evaluation | Accuracy, Precision, Recall and F1 Score at a 0.5 threshold |

## Q2. Data Augmentation and Performance Evaluation

| Step | Description |
|------|-------------|
| Baseline | TF-IDF features and Logistic Regression trained on the original training data |
| Augmentation | **Random deletion**: each word is dropped with 15% probability; reviews with 3 words or fewer are left unchanged and at least one word is always kept |
| Augmented training set | Each original review plus one augmented copy (with the same label), doubling the training size |
| Augmented model | New TF-IDF vectorizer and Logistic Regression fit on the augmented set |
| Comparison | Metrics table and grouped bar chart (before vs. after), evaluated on the same untouched test set |

## Tech Stack

- Python 3
- NumPy, pandas, Matplotlib
- scikit-learn
- gensim
- TensorFlow / Keras

## Getting Started

### Option 1: Google Colab

Upload `NLP_Assignment_2_Word2Vec_LSTM_Data_Augmentation.ipynb` to [Google Colab](https://colab.research.google.com/) and run all cells. The first cell installs `gensim`.

### Option 2: Run locally

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# (Optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install numpy pandas matplotlib scikit-learn gensim tensorflow jupyter

# Launch the notebook
jupyter notebook NLP_Assignment_2_Word2Vec_LSTM_Data_Augmentation.ipynb
```

> Note: The notebook passes `input_length` to the Keras `Embedding` layer, which newer Keras versions (3.x) have removed. If you see an error, delete that argument or use TensorFlow 2.15 or older.

## Project Structure

```
.
├── NLP_Assignment_2_Word2Vec_LSTM_Data_Augmentation.ipynb
└── README.md
```

## Key Takeaways

- Word2Vec embeddings can be used as a fixed (non-trainable) input layer for an LSTM classifier.
- Data augmentation does not guarantee better results; the outcome depends on the dataset, the augmentation method and the model.
- With only 40 samples, the test set has just 10 reviews, so metrics can vary widely. Treat results as illustrative, not conclusive.

## Possible Extensions

- Try other augmentation methods (synonym replacement, random swap, back-translation).
- Make the embedding layer trainable, or use pretrained vectors (GloVe, fastText).
- Use a larger dataset such as IMDB and cross-validation for more reliable metrics.
- Add a confusion matrix and learning curves.

## License

This project is open source and available under the [MIT License](LICENSE).

## Author

**Your Name**
GitHub: [@your-username](https://github.com/your-username)
