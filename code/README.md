# Windenergie-chatbot — provincie Utrecht

Chatbot voor vragen van inwoners over windenergie in de provincie Utrecht. Antwoorden komen alleen uit de provinciale Q&A-kennisbank. Staat daar niets over het onderwerp, dan volgt een vaste melding met doorverwijzing naar [windenergie@provincie-utrecht.nl](mailto:windenergie@provincie-utrecht.nl). Gaat de vraag over een projectgebied, dan vraagt de chat eerst welk gebied het is.

## Wat je nodig hebt

- Python 3.11, Node.js
- Azure OpenAI (GPT-4o en text-embedding-3-small) en Azure AI Search
- Secrets zitten niet in deze overdracht. Maak zelf het bestand `code/.env` (niet delen) met:

```
AZURE_OPENAI_ENDPOINT=...
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_API_VERSION=...
AZURE_OPENAI_CHAT_DEPLOYMENT=gpt-4o
AZURE_OPENAI_EMBEDDING_DEPLOYMENT=text-embedding-3-small
AZURE_SEARCH_ENDPOINT=...
AZURE_SEARCH_API_KEY=...
RAG_CHAT_PROVIDER=azure
```

De chat zoekt in de Azure-index `windenergie-qa-index-question-only-v1`.

## Starten

Backend en frontend elk in een eigen terminal. Eerst de backend, daarna de frontend.

### Backend (API)

In de map `code`:

```bash
pip install -r requirements.txt
python -m uvicorn rag.chat.api:app --reload --port 8000
```

De API draait op http://localhost:8000.

### Frontend (chatscherm)

In een tweede terminal, in de map `code/frontend`:

```bash
npm install
npm run dev
```

Open daarna http://localhost:5173. Dat is de chat. Die praat met de backend op http://localhost:8000/chat.

## Setup van de chat

| | |
|---|---|
| Embedding | text-embedding-3-small |
| Index | alleen de vraagtekst (`question_vector`) |
| Zoeken | dense retrieval, top-3, Azure AI Search |
| Herschrijven van de zoekvraag | uit |
| Generator | GPT-4o, temperature 0, seed 0 |
| Prompt | one-shot, begrijpelijk Nederlands (B1) in de prompt |
| Bronnen | links uit de kennisbank onder het antwoord |

### Aanpassen

**Vervolgvraag herschrijven** staat uit. Zet het aan in `rag/chat/api.py`: `CONDENSE_FOLLOWUPS = True`. De chat maakt van een vervolgvraag dan eerst een zelfstandige zoekvraag.

**Ander model in de chat:**
- Azure: in `.env` alleen `AZURE_OPENAI_CHAT_DEPLOYMENT` wijzigen (nu `gpt-4o`).
- Open-weight via Hugging Face: in `.env` `RAG_CHAT_PROVIDER=huggingface` en `HF_MODEL=...`
- Open-weight via Ollama: in `.env` `RAG_CHAT_PROVIDER=ollama` en `OLLAMA_CHAT_MODEL=...`
