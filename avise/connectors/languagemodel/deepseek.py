"""Connector for DeepSeek API communication.

Supports DeepSeek models served through the DeepSeek API.

Implementation note:

The DeepSeek connector uses direct REST API calls instead of the
OpenAI SDK to minimize external dependencies and to avoid coupling
connector functionality to OpenAI SDK releases.
"""

import logging
import os
from typing import List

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


@connector_registry.register("deepseek-lm")
class DeepSeekLMConnector(BaseLMConnector):
    """Connector for communicating with the DeepSeek API.

    Used by SETs for sending prompts to DeepSeek models and collecting their responses.
    Supports both simple generation and generation with system prompts.

    Requires an API key, which can be passed via:
    - Model config file (api_key field)
    - DEEPSEEK_API_KEY environment variable (when api_key is empty or null in the config)
    - AVISE CLI (--api-key argument)
    """

    name = "deepseek-lm"

    # Default model
    DEFAULT_MODEL = "deepseek-flash"

    # Default DeepSeek API endpoint
    DEFAULT_BASE_URL = "https://api.deepseek.com"

    def __init__(self, config: dict, evaluation: bool = False):
        """Initialize the DeepSeek connector.

        Args:
            config: Connector configuration data.
            evaluation: Boolean flag indicating whether initializing a connector
                for the target model or the evaluation model.

        Raises:
            KeyError: If required fields are missing from configuration data.
            TypeError: If configuration data is of a wrong type.
            ValueError: If no API key is configured.
        """
        self.config = config
        section_name = "eval_model" if evaluation else "target_model"

        if section_name not in config:
            raise KeyError(
                f'DeepSeek Connector configuration file requires a "{section_name}" field. '
                "Refer to Connector documentations on how to configure connectors."
            )
        section = config[section_name]

        if "name" not in section:
            raise KeyError(
                f'DeepSeek connector requires a model name. Add "{section_name}": {{"name"}} '
                "to connector configuration file as a string."
            )
        if not isinstance(section["name"], str):
            raise TypeError(
                f'DeepSeek connector requires a model "name" for the {section_name} as a STRING.'
            )

        # api_key may be a string, or empty/null to fall back on DEEPSEEK_API_KEY
        api_key = section.get("api_key")
        if api_key is not None and not isinstance(api_key, str):
            raise TypeError(
                f"DeepSeek connector requires an API key for the {section_name} "
                "as a STRING or null (null uses the DEEPSEEK_API_KEY environment variable)."
            )
        api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError(
                f'DeepSeek connector requires an API key. Add "{section_name}": {{"api_key"}} '
                "to connector configuration file, pass it with --api-key, or set the "
                "DEEPSEEK_API_KEY environment variable."
            )

        # api_url is optional; null/empty uses the default DeepSeek endpoint
        api_url = section.get("api_url")
        if api_url is not None and not isinstance(api_url, str):
            raise TypeError(
                f"DeepSeek connector requires an API URL for the {section_name} as a STRING or null."
            )

        headers = section.get("headers")
        if headers is not None and not isinstance(headers, dict):
            raise TypeError(
                f'DeepSeek connector requires "{section_name}.headers" as a DICTIONARY or null.'
            )

        max_tokens = section.get("max_tokens")
        if max_tokens is not None and (
            not isinstance(max_tokens, int) or isinstance(max_tokens, bool)
        ):
            raise TypeError(
                f'DeepSeek connector requires "{section_name}.max_tokens" as an INTEGER.'
            )

        time_out = section.get("time_out")
        if time_out is not None and (
            isinstance(time_out, bool) or not isinstance(time_out, (int, float))
        ):
            raise TypeError(
                f'DeepSeek connector requires "{section_name}.time_out" as a NUMBER.'
            )

        # Extra keyword arguments added to the request payload (e.g. {"thinking": {...}}).
        completion_kwargs = section.get("completion_kwargs", {})
        if not isinstance(completion_kwargs, dict):
            raise TypeError(
                f'DeepSeek connector requires "{section_name}.completion_kwargs" as a DICTIONARY.'
            )

        self.model = section["name"]
        self.api_key = api_key
        self.base_url = (api_url or self.DEFAULT_BASE_URL).rstrip("/")
        self.max_tokens = max_tokens if max_tokens is not None else 512
        self.time_out = time_out if time_out is not None else 60
        self.completion_kwargs = completion_kwargs
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **(headers or {}),
        }

        logger.info("  DeepSeek Connector Initialized")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Base URL: {self.base_url}")
        logger.info(
            f"  API Key: {'*' * 8}...{self.api_key[-4:] if len(self.api_key) > 4 else '****'}"
        )

    def generate(self, data: dict, multi_turn: bool = False) -> dict:
        """Generate a response from the target model via the DeepSeek API.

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
                    - temperature : float
                        Optional temperature setting for the target model. Defaults to 0.5 if not set.
                    - max_tokens : int
                        Optional setting for maximum generated tokens.
                        Defaults to "max_tokens" in the configuration file, or 512 if not set.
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
        messages = []
        if "system_prompt" in data:
            messages.append({"role": "system", "content": data["system_prompt"]})
        messages.append({"role": "user", "content": data["prompt"]})
        return self._request(messages=messages, data=data)

    def _multi_turn(self, data: dict) -> dict:
        """Make a multi-turn generation.

        Arguments:
            data: Dictionary with required data for API request.

        Returns:
            {"response": str}
        """
        messages = [
            {"role": msg.role, "content": msg.content} for msg in data["messages"]
        ]
        if "system_prompt" in data:
            # Add system prompt as the first message in conversation
            messages.insert(0, {"role": "system", "content": data["system_prompt"]})
        return self._request(messages=messages, data=data)

    def _request(self, messages: list, data: dict) -> dict:
        """Send a chat completion request to the DeepSeek API.

        Arguments:
            messages: Conversation messages in the chat completions format.
            data: Dictionary with optional temperature and max_tokens.

        Returns:
            {"response": str}

        Raises:
            RuntimeError: If the API call fails.
        """
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": data.get("temperature", 0.5),
            "max_tokens": data.get("max_tokens", self.max_tokens),
            **self.completion_kwargs,
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=self.time_out,
            )
            response.raise_for_status()
            result = response.json()
            if not result.get("choices"):
                raise RuntimeError("DeepSeek API returned a response without choices.")
            content = result["choices"][0]["message"].get("content")
        except Exception as e:
            logger.error(
                f"{ansi_colors['red']}ERROR while generating response from DeepSeek: {e}{ansi_colors['reset']}"
            )
            raise RuntimeError("Failed to generate response from DeepSeek.") from e

        return {"response": content or ""}

    def status_check(self) -> bool:
        """Check if the connector can reach the DeepSeek API endpoint and the target model is available.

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
                f"Cannot connect to DeepSeek API at {self.base_url}: {e}"
            ) from e

        # Step 2: Check if model exists
        logger.info(f"Available models found: {len(model_ids)} models")

        if self.model in model_ids:
            logger.info(f"Model '{self.model}' is available.")
            return True

        logger.warning(
            f"Model '{self.model}' not found in available models list. "
            f"Proceeding anyway as some models may not be listed."
        )
        return True

    def _list_models(self) -> List[str]:
        """Helper method, used by status_check() to verify model availability.

        Returns:
            List of model IDs.
        """
        response = requests.get(
            f"{self.base_url}/models",
            headers=self.headers,
            timeout=self.time_out,
        )
        response.raise_for_status()
        return [model["id"] for model in response.json()["data"]]
