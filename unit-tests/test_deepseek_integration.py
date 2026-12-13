"""Integration test for the DeepSeek connector.

Verifies API connectivity, model availability, and single-turn response
generation using the DeepSeek REST API.

Requires a valid DEEPSEEK_API_KEY environment variable.
"""

import os
from avise.connectors.languagemodel.deepseek import DeepSeekLMConnector

connector = DeepSeekLMConnector(
    {
        "target_model": {
            "connector": "deepseek-lm",
            "type": "language_model",
            "name": "deepseek-flash",
            "api_key": os.environ["DEEPSEEK_API_KEY"],
            "api_url": "",
            "headers": None,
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
