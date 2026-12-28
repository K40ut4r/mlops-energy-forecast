# Local assistant (Ollama)

The dashboard's *Assistant* tab writes a daily briefing and answers questions about the forecast, in English or French, with a model running locally through Ollama. No data leaves the machine.

## Design: computed facts, generated wording

Small models word things well and compute badly. So `assistant/facts.py` computes every number (totals, peak, comparisons, model error, monitoring status) and writes each one as a **complete sentence**. The model receives only these facts. Its system prompt tells it to copy numbers unchanged, never to combine numbers from different facts, never to give equipment instructions or savings estimates (spec exclusions), and to answer in the chosen language. The facts are shown in the dashboard ("What the assistant knows"), so every claim can be checked.

## Model choice

Benchmarked on the user's installed models (RTX 2060, 6 GB):

| Model | Size | Short 5-fact prompt | 10-fact briefing, EN + FR | Verdict |
|---|---|---|---|---|
| **qwen3.5:4b** | 3.3 GB | 14.9 s on first load, one mislabelled period | every number exact in EN and FR, about 4 s once loaded | **primary** |
| phi4-mini | 2.5 GB | 11.5 s, exact | leaked "(FACT 5)" tags, mixed up "last week" in French | fallback |
| llama3.2:3b | 2.0 GB | 10.5 s, arithmetic error ("16 kWh lower", actually 93) | | rejected |
| mistral:7b | 4.4 GB | 22.8 s, invented "899 kWh" and a wrong percentage | | rejected |
| deepseek-r1:1.5b, qwen2.5-coder:3b | | not tested: a reasoning model too small for this, and a code model | | |

`params.yaml → assistant.models: [qwen3.5:4b, phi4-mini:latest]`. The client uses the first one installed, with `think: false` and temperature 0.2. If Ollama isn't running, the dashboard shows how to start it and everything else keeps working.

## Setup

```powershell
ollama pull qwen3.5:4b
ollama serve
```

In Docker, the dashboard reaches the host's Ollama at `http://host.docker.internal:11434`.
