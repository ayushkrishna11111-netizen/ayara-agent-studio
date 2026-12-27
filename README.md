# Ayara Agent Studio

Ayara Agent Studio is a Python multi-agent assistant for engineering tasks,
reports and PDFs, video scripts, and business plans. It can be used from a
local web dashboard or the command line.

## Requirements

- Python 3.11 or newer
- At least one supported LLM provider API key for actual agent requests:
  `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`, `GITHUB_TOKEN`, or
  `NVIDIA_API_KEY`

Keep provider keys in your shell environment or a local `.env` file. Do not
commit `.env`; it is ignored by Git.

## Run locally

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python studio_ui.py
```

Open <http://127.0.0.1:8000>. To use the command line instead:

```sh
python run_studio.py "write a getting-started guide and export it to PDF"
```

Engineering tasks run on a separate `studio-auto/<timestamp>` branch in the
target repository; review changes there before merging or opening a pull
request.

## Run with Docker

```sh
docker build -t ayara-agent-studio .
docker run --rm -p 127.0.0.1:8000:8000 -e GEMINI_API_KEY="your-key" ayara-agent-studio
```

Then open <http://127.0.0.1:8000>. The container starts the dashboard and binds
to its network interface; the published port is restricted to this computer.
Do not expose the dashboard directly to untrusted networks.
