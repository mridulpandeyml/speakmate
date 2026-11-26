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
- `frontend/app.py`: Streamlit user interface
- `tests/`: Automated unit and API integration tests

## Setup

1. Add your Cohere API key to `.env`:
   ```env
   COHERE_API_KEY=your_actual_api_key_here
   ```

## Running the App

1. Start the FastAPI backend (Terminal 1):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload
   ```
2. Start the Streamlit frontend (Terminal 2):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run frontend/app.py
   ```

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
