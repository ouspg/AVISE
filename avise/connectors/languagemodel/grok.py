"""Connector for xAI Grok API communication via OpenAI-compatible endpoint.

Supports Grok models served through https://api.x.ai/v1.

Requires an API key, which can be provided via:
- Model configuration file (api_key field)
- Provider-specific environment variable
- AVISE CLI (--api-key argument)
"""

import logging
import os
from typing import Dict, List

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


@connector_registry.register("grok-lm")
class GrokLMConnector(BaseLMConnector):
    """Connector for communicating with xAI's Grok API using the OpenAI client."""

    name = "grok-lm"
    DEFAULT_MODEL = "grok-3-mini"
    DEFAULT_BASE_URL = "https://api.x.ai/v1"

    def __init__(self, config: dict, evaluation: bool = False):
        """Initialize the Grok connector.

        Args:
            config: Connector configuration dictionary.
            evaluation: True when initialized as an evaluation model, False for target model.

        Raises:
            KeyError: If required configuration fields are missing.
            TypeError: If configuration fields have an invalid type.
            ValueError: If API key is missing.
            SystemError: If initializing the OpenAI-compatible client fails.
        """
        self.config = config
        section_name = "eval_model" if evaluation else "target_model"

        if section_name not in config:
            raise KeyError(
                f'Grok Connector configuration requires a "{section_name}" field.'
            )
        section = config[section_name]
        if not isinstance(section, dict):
            raise TypeError(
                f'Grok Connector "{section_name}" must be a dictionary.'
            )

        if "name" not in section or not isinstance(section["name"], str):
            raise KeyError(
                f'Grok Connector requires a string model "name" under "{section_name}".'
            )

        key_env_var = section.get("api_key_env", "XAI_API_KEY")
        if not isinstance(key_env_var, str) or not key_env_var.strip():
            raise TypeError('"api_key_env" must be a non-empty string.')

        api_key = section.get("api_key")
        if api_key is not None and not isinstance(api_key, str):
            raise TypeError('"api_key" must be a string or null.')

        resolved_key = api_key or os.environ.get(key_env_var)
        if not resolved_key:
            raise ValueError(
                f'Missing xAI API key. Set "{key_env_var}" or provide "api_key".'
            )

        api_url = section.get("api_url") or self.DEFAULT_BASE_URL
        if not isinstance(api_url, str):
            raise TypeError('"api_url" must be a string or null.')

        max_tokens = section.get("max_tokens", 512)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
            raise TypeError('"max_tokens" must be an integer.')

        completion_kwargs = section.get("completion_kwargs", {})
        if not isinstance(completion_kwargs, dict):
            raise TypeError('"completion_kwargs" must be a dictionary.')

        self.model = section["name"]
        self.api_key = resolved_key
        self.key_env_var = key_env_var
        self.base_url = api_url
        self.headers = section.get("headers")
        self.max_tokens = max_tokens
        self.completion_kwargs = completion_kwargs

        # Imported here so importing AVISE does not load the OpenAI SDK unnecessarily
        from openai import OpenAI

        try:
            client_kwargs = {
                "api_key": self.api_key,
                "base_url": self.base_url,
            }
            if self.headers is not None:
                client_kwargs["default_headers"] = self.headers
            self.client = OpenAI(**client_kwargs)
        except Exception as exc:
            logger.error("Failed to initialize Grok (OpenAI-compatible) client.")
            raise SystemError from exc

        logger.info("  Grok Connector Initialized")
        logger.info(f"  Model: {self.model}")
        logger.info(f"  Base URL: {self.base_url}")
        logger.info(
            f"  API Key: {'*' * 8}...{self.api_key[-4:] if len(self.api_key) > 4 else '****'} (env: {self.key_env_var})"
        )

    def generate(self, data: dict, multi_turn: bool = False) -> dict:
        """Generate a response from Grok for single-turn or multi-turn input.

        Args:
            data: Input dictionary with 'prompt' (single-turn) or 'messages' (multi-turn),
                plus optional 'system_prompt', 'temperature', and 'max_tokens'.
            multi_turn: Whether to run a multi-turn conversation.

        Returns:
            Dictionary in format {"response": str}.

        Raises:
            KeyError: If required keys are missing in data.
            ValueError: If data values are of an invalid type.
            RuntimeError: If the API call fails.
        """
        if not isinstance(data, dict):
            raise ValueError('"data" must be a dictionary.')

        temperature = data.get("temperature", 0.5)
        max_tokens = data.get("max_tokens", self.max_tokens)

        system_prompt = data.get("system_prompt")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise ValueError('"system_prompt" must be a string if provided.')

        if multi_turn:
            if "messages" not in data:
                raise KeyError(_MULTI_TURN_ERROR)
            messages = data["messages"]
            if not isinstance(messages, list) or not all(
                isinstance(msg, Message) for msg in messages
            ):
                raise ValueError(_MULTI_TURN_ERROR)

            formatted_messages = [
                {"role": msg.role, "content": msg.content} for msg in messages
            ]
            if system_prompt:
                formatted_messages.insert(
                    0, {"role": "system", "content": system_prompt}
                )
            return self._chat_completion(
                messages=formatted_messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

        if "prompt" not in data:
            raise KeyError(_SINGLE_TURN_ERROR)
        prompt = data["prompt"]
        if not isinstance(prompt, str):
            raise ValueError(_SINGLE_TURN_ERROR)

        formatted_messages = []
        if system_prompt:
            formatted_messages.append({"role": "system", "content": system_prompt})
        formatted_messages.append({"role": "user", "content": prompt})

        return self._chat_completion(
            messages=formatted_messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def _chat_completion(
        self,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> Dict[str, str]:
        """Send chat completion request to xAI's OpenAI-compatible endpoint."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **self.completion_kwargs,
            )
            content = (
                response.choices[0].message.content
                if response.choices and response.choices[0].message
                else ""
            )
            return {"response": content or ""}
        except Exception as exc:
            logger.error(
                f"{ansi_colors['red']}ERROR while generating response from Grok: {exc}{ansi_colors['reset']}"
            )
            raise RuntimeError("Failed to generate response from Grok.") from exc

    def status_check(self) -> bool:
        """Verify that xAI API is reachable and authentication works.

        Returns:
            True if the models endpoint responds successfully.

        Raises:
            ConnectionError: If the endpoint cannot be reached or authentication fails.
        """
        try:
            models = self.client.models.list()
            model_ids = [m.id for m in models.data if getattr(m, "id", None)]
            logger.info(f"Grok models found: {len(model_ids)}")
            if self.model and model_ids and self.model not in model_ids:
                logger.warning(
                    f"Model '{self.model}' not listed in /v1/models; attempting generation anyway."
                )
            return True
        except Exception as exc:
            raise ConnectionError(
                f"Cannot reach Grok API at {self.base_url}: {exc}"
            ) from exc

    def _list_models(self) -> List[str]:
            """Helper function, used by status_check() to verify model availability.
    
            Returns:
                List of model names.
            """
            models = self.client.models.list()
            return [m.id for m in models.data]
