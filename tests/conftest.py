import os
import sys
from pathlib import Path

# The smoke tests cover the offline, no-key mode: no key, no network, and no platform-injected
# Mind/Model Router connection either (AGENTGATEWAY_BASE_URL is checked first in main.py -
# unsetting only the API keys would leave this at the mercy of whatever happens to be in the
# environment it runs in).
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("LLM_PROVIDER", None)
os.environ.pop("AGENTGATEWAY_BASE_URL", None)

# Let the tests import main.py from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
