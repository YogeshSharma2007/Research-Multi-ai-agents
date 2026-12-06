# Research Agent (LangGraph + SQLite + OpenRouter)

Research -> Critic + Counter-Argument -> Judge -> Synthesis -> Human Review

## Setup
```bash
python -m venv .venv
source .venv/bin/activate      
pip install -r requirements.txt
cp .env.example .env             
```
Open `.env` and set your key from https://openrouter.ai/keys:
```
OPENROUTER_API_KEY=
MODEL=  # any model id from https://openrouter.ai/models
```

## Use
```bash
python agent.py ask "Is remote work productive?" -f sample.txt -r 2
python agent.py history
python agent.py show 1
```
- `-f` plain text file (repeatable), `-r` debate rounds (1-5)
- Review step: press Enter to approve, or type changes
- Runs are saved in `research.db` (SQLite)
- No key? Set `DEMO=1` to test the flow with placeholder replies
