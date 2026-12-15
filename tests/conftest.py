import os
import sys
from pathlib import Path

# The smoke tests cover the offline, no-key mode: no key, no network, and no platform-injected
# Mind address either (main.py tries Mind first - unsetting only the API keys would leave this
# at the mercy of whatever happens to be in the environment it runs in).
for name in (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "LLM_PROVIDER",
    "MODEL_NAME",
    "MIND_MODEL_BASE_URL",
    "AGENTGATEWAY_LLM_BASE_URL",
    "AGENTGATEWAY_BASE_URL",
):
    os.environ.pop(name, None)

# Let the tests import main.py from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
