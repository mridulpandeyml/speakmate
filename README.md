# SpeakMate AI – AI-Powered English Speaking Coach

SpeakMate AI generates personalized English reading passages, records your voice via Streamlit's built-in microphone recorder, evaluates accuracy and acoustic fluency with Whisper + Librosa, and delivers tailored coaching feedback with Cohere.

## Project Structure

- `backend/config.py`: Environment configuration (`python-dotenv`)
- `backend/schemas.py`: Shared Pydantic models
- `backend/llm_client.py`: Cohere structured JSON helper (`command-a-03-2025`)
- `backend/modules/passage_generator.py`: Module 1 – Cohere passage generation
- `backend/modules/speech_evaluator.py`: Module 2 – Whisper transcription, word comparison, Librosa metrics
- `backend/modules/feedback_generator.py`: Module 3 – Cohere personalized coaching feedback
- `backend/main.py`: FastAPI central backend
- `frontend/app.py`: Streamlit user interface (supports FastAPI mode locally or standalone mode on Streamlit Cloud)
- `packages.txt`: System audio packages for Streamlit Community Cloud (`ffmpeg`, `libsndfile1`)
- `tests/`: Automated unit and API integration tests

## Running Locally (FastAPI + Streamlit)

1. Add your Cohere API key to `.env`:
   ```env
   COHERE_API_KEY=your_actual_api_key_here
   ```
2. Start the FastAPI backend (Terminal 1):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
   ```
3. Start the Streamlit frontend (Terminal 2):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend/app.py
   ```

## Deploying to Streamlit Community Cloud

`frontend/app.py` automatically runs in standalone mode when no FastAPI server is reachable, and reads secrets from Streamlit Community Cloud (`st.secrets`).

1. Push this repository to GitHub.
2. In [share.streamlit.io](https://share.streamlit.io/), create an app pointing to `frontend/app.py`.
3. Add your secrets in **App settings → Secrets**:
   ```toml
   COHERE_API_KEY = "your_actual_cohere_api_key"
   WHISPER_MODEL = "tiny"
   ```
   *(Using `tiny` is recommended on Streamlit Cloud's free tier to fit comfortably within memory limits.)*

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
