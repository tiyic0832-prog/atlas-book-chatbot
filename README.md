# Atlas — AI Book Recommendation Chatbot

RAG-powered chatbot for discovering books by topic, mood, or title.

## Tech Stack
- Flask · Pinecone · LLaMA 70B · MiniLM · Claude API

## Evaluation
- Response Quality : 0.69/1.0 (Claude-evaluated)
- Faithfulness     : 0.77/1.0 (Claude-evaluated)
- Vectors          : 22,179 indexed in Pinecone

## Setup
pip install -r requirements.txt
python app.py