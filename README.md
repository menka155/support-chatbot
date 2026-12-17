# Offline Customer-Support FAQ Chatbot

A customer-support / FAQ chatbot that runs **entirely on your machine**: no third-party AI APIs, no API keys, no `.env` secrets and no network calls at runtime. It combines NLTK preprocessing, TF-IDF + cosine-similarity intent matching, follow-up awareness and persistent SQLite logging, served through FastAPI with a dark, glassmorphism-style web UI.

## Features

- **Fully offline:** local NLP only (NLTK + scikit-learn). Conversations never leave your computer.
- **NLP preprocessing:** lowercasing, tokenization, punctuation and stopword removal, lemmatization (WordNet, with a rule-based fallback if NLTK data is unavailable).
- **Intent / FAQ matching:** TF-IDF (unigrams + bigrams) with cosine similarity over 23 seeded intents.
- **Conversation context:** tracks the active topic and last intent so follow-ups like *"What about refunds for that?"* or *"How long does it take?"* stay on topic.
- **Confidence tiers:** direct answer, hedged answer ("I think this is what you're asking about"), or fallback with suggested questions.
- **SQLite logging:** every turn is stored with `id`, `session_id`, `user_message`, `bot_response`, `matched_intent`, `confidence_score`, `timestamp`. Context is restored from the log after a restart.
- **FastAPI backend:** `/chat`, `/logs`, `/health`, auto-generated Swagger docs at `/docs`.
- **Web UI:** responsive dark navy / electric blue / purple chat interface, no external fonts, scripts or CDNs.

## Project structure

```
support_bot/
├── app.py            # FastAPI server: /chat, /logs, /health and the web UI
├── nlp_engine.py     # NLTK preprocessing, TF-IDF matching, context tracking
├── database.py       # SQLite: interaction logs + FAQ storage
├── seed_faqs.py      # FAQ knowledge base + seeding script
├── config.py         # Settings and thresholds
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick start

Requires Python 3.9+.

Clone or download this repository, open a terminal in the project folder (the one containing `app.py`), then:

```bash
python -m venv venv
source venv/bin/activate          # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

python app.py
```

`app.py` opens http://127.0.0.1:8000 in your browser automatically. The FAQ table is seeded on first start (or run `python seed_faqs.py` manually).

> *> **First run:** The chatbot runs in strictly offline mode. NLTK automatic downloads are disabled (`NLTK_AUTO_DOWNLOAD = False`). If NLTK resources are unavailable, built-in fallback preprocessing is used. No internet connection is required at runtime.

## API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send a message, get an answer plus intent, confidence and suggestions |
| `GET`  | `/logs` | Interaction history, newest first (`session_id`, `limit`, `offset`) |
| `GET`  | `/health` | Liveness check |
| `GET`  | `/docs` | Interactive Swagger documentation |

Example:

```bash
curl -X POST http://127.0.0.1:8000/chat \
     -H "Content-Type: application/json" \
     -d '{"message": "How do I get a refund?", "session_id": "demo1"}'
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body '{"message":"How do I get a refund?","session_id":"demo1"}'
```

Response fields: `session_id`, `response`, `matched_intent`, `confidence`, `topic`, `is_followup`, `suggestions`, `log_id`.

## How it works

1. **Preprocess:** text is lowercased, contractions are normalized, punctuation and stopwords are removed (negations like "not" are kept) and words are lemmatized.
2. **Match:** the message is vectorized with TF-IDF and compared (cosine similarity) against every example question; an intent's score is its best match.
3. **Follow-ups:** a message counts as a follow-up when there is an active topic, no strong standalone match, and it contains words like *that / it / those*, phrases like *what about*, or at most two content words. The previous turn's keywords are then added to the query and the active topic gets a small boost.
4. **Respond and log:** the answer is chosen by confidence tier, context is updated and the turn is written to SQLite.

## Configuration

Edit `config.py` to change the company name, support email/phone shown in answers, confidence thresholds, context length, session timeout, host and port.

## Adding your own FAQs

Add entries to `FAQS` in `seed_faqs.py`:

```python
_faq("intent_name", "topic", ["Example question 1", "Example question 2"], "The answer text.")
```

Then run `python seed_faqs.py` and restart the app. Answers can use `{company}`, `{email}` and `{phone}` placeholders. More example questions per intent means better matching.

## Limitations

- Matching is lexical (TF-IDF), not semantic, so heavily paraphrased questions may fall back.
- Context tracking is heuristic and aimed at short follow-ups within one topic.
- The seeded FAQ answers are sample data for a fictional store; replace them with your own.

## Tech stack

Python, FastAPI, Uvicorn, Pydantic, NLTK, scikit-learn, NumPy, SQLite.
