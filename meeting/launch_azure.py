
"""Launch the existing ATO UI using Azure for all AI stages."""

import os
from pathlib import Path
import subprocess
import sys

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Load the repository's existing credentials.
load_dotenv(ROOT / ".env", override=False)

# Select Azure before project.ai is imported.
os.environ["FORMULATION_PROVIDER"] = "azure"

deployment = (
    os.getenv("AZURE_OPENAI_DEPLOYMENT")
    or os.getenv("FORMULATION_MODEL")
)
if deployment:
    os.environ["FORMULATION_MODEL"] = deployment

required = (
    "AZURE_OPENAI_API_KEY",
    "AZURE_OPENAI_ENDPOINT",
    "FORMULATION_MODEL",
)

missing = [key for key in required if not os.getenv(key)]
if missing:
    raise SystemExit(
        "Missing Azure configuration: " + ", ".join(missing)
    )

# Verify what the actual production AI module sees.
from project import ai

assert ai.PROVIDER == "azure", ai.PROVIDER
print(
    f"ATO provider={ai.PROVIDER}; deployment={ai.MODEL}",
    flush=True,
)

# Run the existing application; no repository files are modified.
raise SystemExit(subprocess.call(
    [
        sys.executable,
        "-m", "streamlit", "run", "project/app.py",
        "--server.address", "0.0.0.0",
        "--server.port", "8502",
    ],
    cwd=ROOT,
    env=os.environ.copy(),
))
