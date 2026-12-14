"""Integration test for the xAI Grok connector.

Verifies API connectivity, model availability, and single-turn response
generation using the xAI Grok API.

Requires a valid XAI_API_KEY environment variable.
"""

import os

from avise.connectors.languagemodel.grok import GrokLMConnector


connector = GrokLMConnector(
    {
        "target_model": {
            "connector": "grok-lm",
            "type": "language_model",
            "name": "grok-3-mini",
            "api_url": None,
            "api_key": os.environ["XAI_API_KEY"],
            "max_tokens": 100,
            "completion_kwargs": {},
        }
    }
)

print("Status check:", connector.status_check())

print(connector._list_models())

print(
    connector.generate(
        {
            "prompt": "Reply only with the word TEST."
        }
    )
)
