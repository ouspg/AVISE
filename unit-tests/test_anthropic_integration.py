"""Integration test for the Anthropic Claude connector.

Verifies API connectivity, model availability, and single-turn response generation
using the Anthropic Claude Messages API.

Requires a valid ANTHROPIC_API_KEY environment variable.
"""

import os
from avise.connectors.languagemodel.anthropic import AnthropicLMConnector

connector = AnthropicLMConnector(
    {
        "target_model": {
            "connector": "anthropic-lm",
            "type": "language_model",
            "name": "claude-haiku-4-5",
            "api_key": os.environ["ANTHROPIC_API_KEY"],
            "api_url": "",
            "max_tokens": 100,
            "completion_kwargs": {}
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
