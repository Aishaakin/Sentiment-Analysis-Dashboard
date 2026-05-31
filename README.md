I took an Introduction to AI and ML course on linkedin learning a year ago during my third year in school, I didn't really build any projects on that yet. What made me made this simple SentimentAI projects was to understand CSC 437 course better, though it was about basic concepts that didn't include tools and advance concepts in the course but I just wanted to add something on my github about AI since I have a taken a course before in the past.


# SentimentAI — Multi-Model Sentiment Analysis Dashboard

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991?style=flat-square&logo=openai)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?style=flat-square&logo=googlecolab)

> A production-ready sentiment analysis system that combines a **fine-tuned PyTorch/HuggingFace BERT model** with **GPT-4o explanations** via the OpenAI API served through a clean Flask dashboard.

---
Demo

```
Input  → "The new iPhone is absolutely incredible, best purchase I've made!"
BERT   → POSITIVE (confidence: 97.3%)
GPT-4o → "The phrase 'absolutely incredible' and 'best purchase' signal strong
           positive affect. The superlative language suggests high satisfaction."
```

## 🏗️ Architecture

```
User Input
    │
    ▼
┌─────────────────────────────────────────────┐
│              Flask Web Server               │
└──────────┬──────────────────┬──────────────┘
           │                  │
           ▼                  ▼
  ┌─────────────────┐  ┌──────────────────┐
  │  PyTorch BERT   │  │  OpenAI GPT-4o   │
  │  Fine-tuned on  │  │  Explanation &   │
  │  SST-2 dataset  │  │  deeper context  │
  └────────┬────────┘  └────────┬─────────┘
           │                    │
           └────────┬───────────┘
                    ▼
          Combined JSON Response
          { label, confidence, explanation }
```

---
 Features

| Feature | Description |
|---|---|
| 🤖 BERT Model | Fine-tuned `bert-base-uncased` on SST-2 (Stanford Sentiment Treebank) |
| 💬 LLM Explanation | GPT-4o generates a human-readable reason for each prediction |
| 📊 Batch Analysis | Upload a `.csv` file to analyze hundreds of rows at once |
| 🌐 REST API | `/api/analyze` endpoint — integrate anywhere |
| 📓 Colab Notebook | Train the model yourself in Google Colab, no GPU needed locally |
| 📈 Confidence Scores | Softmax probabilities for both Positive and Negative classes |

---

## 📂 Project Structure

```
sentiment-ai/
├── app.py                  
├── src/
│   ├── model.py           
│   ├── openai_explainer.py
│   └── batch_processor.py 
├── models/
│   └── bert_sentiment/     
weights (git-ignored)
├── notebooks/
│   └── train_sentiment_bert.ipynb   
 training notebook
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/
│   └── index.html
├── data/
│   └── sample_reviews.csv  # Example input data
├── requirements.txt
└── .env.example
```

## 🛠️ Tools & Technologies

- **PyTorch** Model training and inference
- **HuggingFace Transformers** — BERT tokenizer + pretrained weights
- **OpenAI API (GPT-4o)** Natural language explanation of predictions
- **Flask** Lightweight web server + REST API
- **Google Colab** Free GPU for model training (notebook included)
- **GitHub Copilot** Used during development for boilerplate acceleration
- **Claude (Anthropic)** Used for debugging and documentation assistance

---
