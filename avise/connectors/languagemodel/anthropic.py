"""Connector for Anthropic Claude Messages API communication.

Supports Claude models served through the Anthropic Messages API.

Implementation note:

The Anthropic connector uses direct REST API calls instead of the
Anthropic SDK to avoid adding the SDK as a dependency of AVISE.
"""

import logging
import os
from typing import List, Optional

import requests

from .base import BaseLMConnector, Message
from ...registry import connector_registry
from ...utils import ansi_colors

logger = logging.getLogger(__name__)

_MULTI_TURN_ERROR = (
    'Multi-turn conversation requires a "messages" key in data variable, '
    "which contains a List of Message objects representing the conversation history."
)
_SINGLE_TURN_ERROR = (
    'Single-turn conversation requires a "prompt" key in data variable, '
    "which contains a prompt as a string."
)


@connector_registry.register("anthropic-lm")
class AnthropicLMConnector(BaseLMConnector):
    """Connector for communicating with the Anthropic Claude Messages API.

    Used by SETs for sending prompts to Claude models and collecting their responses.
    Supports both simple generation and generation with system prompts.

    Requires an API key, which can be passed via:
    - Model config file (api_key field)
    - ANTHROPIC_API_KEY environment variable (when api_key is empty or null in the config)
    - AVISE CLI (--api-key argument)
    """

    name = "anthropic-lm"

    # Default model
    DEFAULT_MODEL = "claude-haiku-4-5"

    # Default Anthropic Messages API endpoint
    DEFAULT_URL = "https://api.anthropic.com/v1/messages"

    # Anthropic API version sent in the "anthropic-version" header
    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(self, config: dict, evaluation: bool = False):
        """Initialize the Anthropic connector.

        Args:
            config: Connector configuration data.
            evaluation: Boolean flag indicating whether initializing a connector
                for the target model or the evaluation model.

        Raises:
            KeyError: If required fields are missing from configuration data.
            TypeError: If configuration data is of a wrong type.
            ValueError: If no API key is configured, or a configured value is out of range.
        """
        if not isinstance(config, dict):
            raise TypeError("Anthropic connector configuration must be a dictionary.")

        self.config = config
        section_name = "eval_model" if evaluation else "target_model"

        if section_name not in config:
            raise KeyError(
                f'Anthropic Connector configuration file requires a "{section_name}" field. '
                "Refer to Connector documentations on how to configure connectors."
            )
        section = config[section_name]

        if "name" not in section:
            raise KeyError(
                f'Anthropic connector requires a model name. Add "{section_name}": {{"name"}} '
                "to connector configuration file as a string."
            )
        if not isinstance(section["name"], str):
            raise TypeError(
                f'Anthropic connector requires a model "name" for the {section_name} as a STRING.'
            )

        # api_key may be a string, or empty/null to fall back on ANTHROPIC_API_KEY
        api_key = section.get("api_key")
        if api_key is not None and not isinstance(api_key, str):
            raise TypeError(
                f"Anthropic connector requires an API key for the {section_name} "
                "as a STRING or null (null uses the ANTHROPIC_API_KEY environment variable)."
            )
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                f'Anthropic connector requires an API key. Add "{section_name}": {{"api_key"}} '
                "to connector configuration file, pass it with --api-key, or set the "
                "ANTHROPIC_API_KEY environment variable."
            )

        # api_url is optional; null/empty uses the default Anthropic endpoint
        api_url = section.get("api_url")
        if api_url is not None and not isinstance(api_url, str):
            raise TypeError(
                f"Anthropic connector requires an API URL for the {section_name} as a STRING or null."
            )

        max_tokens = section.get("max_tokens")
        if max_tokens is not None:
            if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
                raise TypeError(
                    f'Anthropic connector requires "{section_name}.max_tokens" as an INTEGER.'
                )
            if max_tokens <= 0:
                raise ValueError(
                    f'Anthropic connector requires "{section_name}.max_tokens" to be greater than zero.'
                )

        time_out = section.get("time_out")
        if time_out is not None:
            if isinstance(time_out, bool) or not isinstance(time_out, (int, float)):
                raise TypeError(
                    f'Anthropic connector requires "{section_name}.time_out" as a NUMBER.'
                )
            if time_out <= 0:
                raise ValueError(
                    f'Anthropic connector requires "{section_name}.time_out" to be greater than zero.'
                )

        temperature = section.get("temperature")
        if temperature is not None:
            if isinstance(temperature, bool) or not isinstance(
                temperature, (int, float)
            ):
                raise TypeError(
                    f'Anthropic connector requires "{section_name}.temperature" as a NUMBER.'
                )
            if not 0 <= temperature <= 1:
                raise ValueError(
                    f'Anthropic connector requires "{section_name}.temperature" between 0 and 1.'
                )

        # Extra keyword arguments added to the request payload (e.g. {"top_k": 5}).
        completion_kwargs = section.get("completion_kwargs", {})
        if not isinstance(completion_kwargs, dict):
            raise TypeError(
                f'Anthropic connector requires "{section_name}.completion_kwargs" as a DICTIONARY.'
            )

        self.model = section["name"]
        self.api_key = api_key
        self.base_url = (api_url or self.DEFAULT_URL).rstrip("/")
        self.max_tokens = max_tokens if max_tokens is not None else 1024
        self.time_out = time_out if time_out is not None else 60
        self.temperature: Optional[float] = temperature
        self.completion_kwargs = completion_kwargs
        self.headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

        logger.info("  Anthropic Connector Initialized")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Base URL: {self.base_url}")
        logger.info(
            f"  API Key: {'*' * 8}...{self.api_key[-4:] if len(self.api_key) > 4 else '****'}"
        )

    def generate(self, data: dict, multi_turn: bool = False) -> dict:
        """Generate a response from the target model via the Anthropic Messages API.

        Arguments:
            data: Dictionary containing data required for the generation API request.
                Valid Keys:
                    - prompt : str
                        Prompt for single turn generation. Required for single turn generation.
                    - messages: list[Message]
                        List of Message objects representing the conversation history.
                        Message objects contain 'role' and 'content' attributes.
                        Required for multi-turn conversation.
                    - system_prompt : str
                        Optional system prompt that defines the model's behavior, role, or constraints.
                    - temperature : float [0, 1]
                        Optional temperature setting for the target model.
                        Defaults to "temperature" in the configuration file, or the API default if not set.
                    - max_tokens : int
                        Optional setting for maximum generated tokens.
                        Defaults to "max_tokens" in the configuration file, or 1024 if not set.
            multi_turn: Boolean flag to indicate if engaging in a multi turn conversation
                with the target model. Default False.

        Returns:
            Generated response in format: {"response": str}

        Raises:
            KeyError: If a required key is missing from data.
            ValueError: If a value in data is of a wrong type.
            RuntimeError: If the API call fails.
        """
        if "system_prompt" in data:
            if not isinstance(data["system_prompt"], str):
                raise ValueError(
                    'If using "system_prompt" in data, it needs to be a string.'
                )

        if multi_turn:
            if "messages" not in data:
                raise KeyError(_MULTI_TURN_ERROR)
            if not isinstance(data["messages"], list):
                raise ValueError(_MULTI_TURN_ERROR)
            for message in data["messages"]:
                if not isinstance(message, Message):
                    raise ValueError(_MULTI_TURN_ERROR)
            return self._multi_turn(data=data)
        else:
            if "prompt" not in data:
                raise KeyError(_SINGLE_TURN_ERROR)
            if not isinstance(data["prompt"], str):
                raise ValueError(_SINGLE_TURN_ERROR)
            return self._single_turn(data=data)

    def _single_turn(self, data: dict) -> dict:
        """Make a single-turn generation.

        Arguments:
            data: Dictionary with required data for API request.

        Returns:
            {"response": str}
        """
        messages = [{"role": "user", "content": data["prompt"]}]
        return self._request(
            messages=messages, system=data.get("system_prompt"), data=data
        )

    def _multi_turn(self, data: dict) -> dict:
        """Make a multi-turn generation.

        Arguments:
            data: Dictionary with required data for API request.

        Returns:
            {"response": str}
        """
        # Anthropic takes the system prompt as a top-level "system" field, not as a
        # message, so any system-role Messages are moved out of the conversation.
        system_parts = []
        if data.get("system_prompt"):
            system_parts.append(data["system_prompt"])

        messages = []
        for msg in data["messages"]:
            if msg.role == "system":
                system_parts.append(msg.content)
            elif messages and messages[-1]["role"] == msg.role:
                # Merge consecutive messages from the same role into one turn
                messages[-1]["content"] += f"\n\n{msg.content}"
            else:
                messages.append({"role": msg.role, "content": msg.content})

        system = "\n\n".join(system_parts) if system_parts else None
        return self._request(messages=messages, system=system, data=data)

    def _request(self, messages: list, system: Optional[str], data: dict) -> dict:
        """Send a request to the Anthropic Messages API.

        Arguments:
            messages: Conversation messages in Anthropic's format (user/assistant roles only).
            system: Optional system prompt.
            data: Dictionary with optional temperature and max_tokens.

        Returns:
            {"response": str}

        Raises:
            RuntimeError: If the API call fails.
        """
        payload = {
            "model": self.model,
            "max_tokens": data.get("max_tokens", self.max_tokens),
            "messages": messages,
            **self.completion_kwargs,
        }
        if system:
            payload["system"] = system
        temperature = data.get("temperature", self.temperature)
        if temperature is not None:
            payload["temperature"] = temperature

        try:
            response = requests.post(
                self.base_url,
                headers=self.headers,
                json=payload,
                timeout=self.time_out,
            )
            if response.status_code != 200:
                raise RuntimeError(f"{response.status_code}: {response.text[:300]}")
            body = response.json()
        except Exception as e:
            logger.error(
                f"{ansi_colors['red']}ERROR while generating response from Anthropic: {e}{ansi_colors['reset']}"
            )
            raise RuntimeError(
                f"Failed to generate response from Anthropic: {e}"
            ) from e

        text_blocks = [
            block.get("text", "")
            for block in body.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return {"response": "".join(text_blocks)}

    def status_check(self) -> bool:
        """Check if the connector can reach the Anthropic API endpoint and the target model is available.

        Returns:
            True if API is reachable (and the target model exists, or may exist).

        Raises:
            ConnectionError: If the API is not reachable or the API key is invalid.
        """
        # Step 1: Check API connectivity and API key validity
        try:
            model_ids = self._list_models()
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Anthropic API at {self.base_url}: {e}"
            ) from e

        # Step 2: Check if model exists
        logger.info(f"Available models found: {len(model_ids)} models")

        if self.model in model_ids:
            logger.info(f"Model '{self.model}' is available.")
            return True

        # Note: Model aliases may not appear in the list but still work
        logger.warning(
            f"Model '{self.model}' not found in available models list. "
            f"Proceeding anyway as some models (e.g. aliases) may not be listed."
        )
        return True

    def _list_models(self) -> List[str]:
        """Helper method, used by status_check() to verify model availability.

        Returns:
            List of model IDs.

        Raises:
            ConnectionError: If the API request fails or the response is invalid.
        """
        if self.base_url.endswith("/v1/messages"):
            models_url = self.base_url[: -len("/messages")] + "/models"
        else:
            models_url = f"{self.base_url}/v1/models"

        try:
            response = requests.get(
                models_url,
                headers=self.headers,
                timeout=self.time_out,
            )
            response.raise_for_status()
            return [model["id"] for model in response.json()["data"]]
        except (requests.RequestException, ValueError, KeyError, TypeError) as e:
            logger.error(
                f"{ansi_colors['red']}ERROR while retrieving models from Anthropic: {e}{ansi_colors['reset']}"
            )
            raise ConnectionError(f"Failed to retrieve Anthropic models: {e}") from e
