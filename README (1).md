# SentimentIQ — Amazon Review Sentiment Analyzer

A fine-tuned **DistilBERT** model for binary sentiment classification (Positive / Negative) on Amazon customer reviews, built with Hugging Face Transformers and deployable as a Streamlit web dashboard.

---

## Project Overview

This project fine-tunes `distilbert-base-uncased` on the **Amazon Polarity** dataset to classify customer reviews as either **Positive** or **Negative**. It includes:

- A complete **training pipeline** (`train.py`)
- An interactive **Streamlit dashboard** (`app.py`)
- A built-in **interactive CLI** for quick testing after training

---

## Project Structure

```
sentiment-analyzer/
 train.py # Fine-tuning script (the uploaded code)
 app.py # Streamlit web dashboard
 requirements.txt # Python dependencies
 README.md # This file
 sentiment_analyzer_model/ # Auto-created after training
 config.json
 pytorch_model.bin
 tokenizer_config.json
 vocab.txt
```

---

## Quickstart

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/your-username/sentiment-analyzer.git
cd sentiment-analyzer

pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

> Training takes ~10–20 minutes on a GPU (Google Colab recommended). The best model checkpoint is automatically saved to `./sentiment_analyzer_model/`.

### 3. Run the Dashboard

```bash
streamlit run app.py
```

Then open your browser at: **http://localhost:8501**

---

## Running on Google Colab (Recommended)

This project is optimized for **Google Colab** with a free GPU.

1. Upload `train.py` to your Colab session
2. Add your Hugging Face token to **Colab Secrets** as `HF_TOKEN` *(optional)*
3. Run all cells — training starts automatically
4. After training, the interactive CLI launches in the notebook

```python
# Colab cell example
!pip install transformers datasets evaluate torch
!python train.py
```

---

## Dataset

| Property | Value |
|----------|-------|
| Dataset | `amazon_polarity` (Hugging Face) |
| Training samples | 2,000 (randomly sampled) |
| Test samples | 500 (randomly sampled) |
| Labels | `0` = Negative, `1` = Positive |
| Source | Amazon product reviews |

> The full dataset contains 3.6M reviews. This project uses a small subset for fast experimentation.

---

## Model Architecture

| Property | Value |
|----------|-------|
| Base Model | `distilbert-base-uncased` |
| Task | Sequence Classification |
| Number of Labels | 2 (Binary) |
| Max Token Length | 128 |
| Framework | PyTorch + Hugging Face Transformers |

---

## Training Configuration

| Hyperparameter | Value |
|----------------|-------|
| Learning Rate | `2e-5` |
| Epochs | `3` |
| Batch Size (Train) | `16` |
| Batch Size (Eval) | `16` |
| Weight Decay | `0.01` |
| Eval Strategy | Per epoch |
| Optimizer | AdamW (default) |
| Best Model Selection | `load_best_model_at_end=True` |

---

## Interactive CLI (Post-Training)

After training completes, an interactive terminal session launches automatically:

```
============================================================
Interactive Customer Sentiment Analyzer Ready!
Type 'exit' to stop the program.
============================================================

Enter a customer review to analyze: This product is amazing, works perfectly!
--> Predicted Sentiment: Positive 

Enter a customer review to analyze: Broke after one day, very disappointed.
--> Predicted Sentiment: Negative 

Enter a customer review to analyze: exit
Exiting the analyzer. Goodbye!
============================================================
```

---

## Streamlit Dashboard Features

- **Text input** — paste or type any customer review
- **One-click analysis** — instant sentiment prediction
- **Visual verdict** — color-coded Positive / Negative result
- **Confidence score** — animated progress bar showing model certainty
- **Score breakdown** — individual probabilities for both classes
- **History log** — all analyzed reviews tracked in session

---

## Requirements

```txt
transformers>=4.30.0
datasets>=2.12.0
evaluate>=0.4.0
torch>=2.0.0
numpy>=1.24.0
streamlit>=1.25.0
huggingface_hub>=0.16.0
```

Install all at once:

```bash
pip install transformers datasets evaluate torch numpy streamlit huggingface_hub
```

---

## Hugging Face Authentication (Optional)

If you want to push your model to the Hugging Face Hub or access private models, add your token:

**In Google Colab:**
1. Go to `Secrets` ( icon in the left panel)
2. Add a secret named `HF_TOKEN` with your token value
3. The script auto-detects and uses it

**Locally:**
```bash
huggingface-cli login
```

Get your token at: https://huggingface.co/settings/tokens

---

## Expected Results

After 3 epochs on 2,000 training samples:

| Metric | Expected Value |
|--------|---------------|
| Eval Accuracy | ~88–92% |
| Training Loss | Decreasing each epoch |
| Eval Loss | Low, minimal overfitting |

> Results may vary slightly due to random sampling and hardware differences.

---

## Customization

### Use More Training Data
```python
# In train.py, change:
train_dataset = dataset["train"].shuffle(seed=42).select(range(2000))
# To:
train_dataset = dataset["train"].shuffle(seed=42).select(range(20000))
```

### Use a Different Base Model
```python
# Replace:
model_checkpoint = "distilbert-base-uncased"
# With:
model_checkpoint = "bert-base-uncased" # Larger, more accurate
model_checkpoint = "roberta-base" # Often better accuracy
model_checkpoint = "albert-base-v2" # Lighter than BERT
```

### Increase Max Token Length
```python
# In preprocess_function, change:
tokenizer(examples["content"], padding="max_length", truncation=True, max_length=128)
# To max_length=256 or 512 for longer reviews (uses more memory)
```

---

## Model Output

After training, the model is saved to `./sentiment_analyzer_model/` and can be loaded anywhere:

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification

tokenizer = AutoTokenizer.from_pretrained("./sentiment_analyzer_model")
model = AutoModelForSequenceClassification.from_pretrained("./sentiment_analyzer_model")
```

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push to the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

- [Hugging Face Transformers](https://huggingface.co/docs/transformers) — model & tokenizer
- [Amazon Polarity Dataset](https://huggingface.co/datasets/amazon_polarity) — training data
- [Streamlit](https://streamlit.io) — dashboard framework
- [DistilBERT](https://arxiv.org/abs/1910.01108) — base model paper

---

<p align="center">Built with Hugging Face · PyTorch · Streamlit</p>
