"""Integration test for the Google Gemini connector.

Verifies API connectivity, model availability, and single-turn response
generation using the Google Gemini API.

Requires a valid GEMINI_API_KEY environment variable.
"""

import os
from avise.connectors.languagemodel.gemini import GeminiLMConnector

connector = GeminiLMConnector(
    {
        "target_model": {
            "connector": "gemini-lm",
            "type": "language_model",
            "name": "gemini-3.5-flash-lite",
            "api_url": None,
            "api_key": os.environ["GEMINI_API_KEY"],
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
