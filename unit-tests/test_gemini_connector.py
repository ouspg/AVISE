"""Unit tests for the Google Gemini connector.

Tests connector initialization, API key configuration, single-turn and
multi-turn generation, system prompts, and additional model parameters.

Also verifies input validation, error handling, and API status checking.

Uses mocked Google GenAI SDK responses without making real API requests.
"""

from unittest.mock import MagicMock, patch

import pytest

from avise.connectors.languagemodel.gemini import (
    GeminiLMConnector,
)
from avise.connectors.languagemodel.base import Message

def test_init(target_config):

    connector = GeminiLMConnector(target_config)

    assert connector.model == "gemini-2.5-flash"

@pytest.fixture
def target_config():
    return {
        "target_model": {
            "connector": "gemini-lm",
            "type": "language_model",
            "name": "gemini-2.5-flash",
            "api_url": None,
            "api_key": "test-key",
            "max_tokens": 100,
            "completion_kwargs": {},
        }
    }

@patch("google.genai.Client")
def test_environment_variable_api_key(
    mock_client,
    monkeypatch,
):
    """Test that Gemini uses SDK environment authentication."""

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "gemini-2.5-flash",
            "api_key": None,
        }
    }

    connector = GeminiLMConnector(config)

    assert connector.api_key is None

    mock_client.assert_called_once_with()

@patch("google.genai.Client")
def test_eval_model_init(
    mock_client,
):

    config = {
        "eval_model": {
            "name": "gemini-2.5-flash",
            "api_key": "test-key",
        }
    }

    connector = GeminiLMConnector(
        config,
        evaluation=True,
    )

    assert connector.model == "gemini-2.5-flash"

@patch("google.genai.Client")
def test_single_turn_generation(
    mock_client,
    target_config,
):

    response = MagicMock()
    response.text = "hello"

    client = MagicMock()

    client.models.generate_content.return_value = response

    mock_client.return_value = client

    connector = GeminiLMConnector(target_config)

    result = connector.generate(
        {
            "prompt": "test"
        }
    )

    assert result["response"] == "hello"

@patch("google.genai.Client")
def test_system_prompt(
    mock_client,
    target_config,
):

    response = MagicMock()
    response.text = "ok"

    client = MagicMock()

    client.models.generate_content.return_value = response

    mock_client.return_value = client

    connector = GeminiLMConnector(target_config)

    connector.generate(
        {
            "prompt": "hello",
            "system_prompt": "You are helpful"
        }
    )

    kwargs = (
        client.models.generate_content.call_args.kwargs
    )

    config = kwargs["config"]

    assert (
        config.system_instruction
        == "You are helpful"
    )

@patch("google.genai.Client")
def test_multi_turn_generation(
    mock_client,
    target_config,
):

    response = MagicMock()
    response.text = "response"

    client = MagicMock()
    client.models.generate_content.return_value = response

    mock_client.return_value = client

    connector = GeminiLMConnector(target_config)

    result = connector.generate(
        {
            "messages": [
                Message(
                    "user",
                    "hello",
                ),
                Message(
                    "assistant",
                    "hi",
                ),
            ]
        },
        multi_turn=True,
    )

    assert result["response"] == "response"

@patch("google.genai.Client")
def test_completion_kwargs(
    mock_client,
):

    response = MagicMock()
    response.text = "ok"

    client = MagicMock()

    client.models.generate_content.return_value = response

    mock_client.return_value = client

    config = {
        "target_model": {
            "name": "gemini-2.5-flash",
            "api_key": "test",
            "completion_kwargs": {
                "top_p": 0.9
            }
        }
    }

    connector = GeminiLMConnector(config)

    connector.generate(
        {
            "prompt": "hello"
        }
    )

    kwargs = (
        client.models.generate_content.call_args.kwargs
    )

    cfg = kwargs["config"]

    assert cfg.top_p == 0.9

def test_invalid_system_prompt(
    target_config,
):

    connector = GeminiLMConnector(
        target_config
    )

    with pytest.raises(ValueError):

        connector.generate(
            {
                "prompt": "hello",
                "system_prompt": 123,
            }
        )

def test_missing_prompt(
    target_config,
):

    connector = GeminiLMConnector(
        target_config
    )

    with pytest.raises(KeyError):

        connector.generate({})

def test_invalid_message_type(
    target_config,
):

    connector = GeminiLMConnector(
        target_config
    )

    with pytest.raises(ValueError):

        connector.generate(
            {
                "messages": [
                    "invalid"
                ]
            },
            multi_turn=True,
        )

@patch.object(
    GeminiLMConnector,
    "_list_models",
)
def test_status_check_success(
    mock_list_models,
    target_config,
):

    mock_list_models.return_value = [
        "models/gemini-2.5-flash"
    ]

    connector = GeminiLMConnector(
        target_config
    )

    assert connector.status_check() is True

@patch.object(
    GeminiLMConnector,
    "_list_models",
)
def test_status_check_failure(
    mock_list_models,
    target_config,
):

    mock_list_models.side_effect = Exception(
        "connection failed"
    )

    connector = GeminiLMConnector(
        target_config
    )

    with pytest.raises(
        ConnectionError
    ):
        connector.status_check()

@patch("google.genai.Client")
def test_config_api_key_overrides_environment(
    mock_client,
    monkeypatch,
):
    """Test that the configured API key is passed to the SDK."""

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "gemini-2.5-flash",
            "api_key": "config-test-key",
        }
    }

    GeminiLMConnector(config)

    mock_client.assert_called_once_with(
        api_key="config-test-key"
    )

@patch("google.genai.Client")
def test_custom_max_tokens(mock_client, target_config):
    """Test that the configured max_tokens value is preserved."""

    target_config["target_model"]["max_tokens"] = 1000

    connector = GeminiLMConnector(target_config)

    assert connector.max_tokens == 1000

@pytest.mark.parametrize(
    "invalid_value",
    ["1000", 1.5, True, False, [], {}],
)
def test_invalid_max_tokens(invalid_value, target_config):
    """Test that invalid max_tokens values are rejected."""

    target_config["target_model"]["max_tokens"] = invalid_value

    with pytest.raises(TypeError):
        GeminiLMConnector(target_config)


def test_missing_api_key_raises_value_error(monkeypatch):
    """Test that a missing API key raises ValueError, like the other connectors."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
    config = {"target_model": {"name": "gemini-2.5-flash", "api_key": ""}}

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiLMConnector(config)


def test_missing_model_name_raises():
    with pytest.raises(KeyError):
        GeminiLMConnector({"target_model": {"api_key": "test-key"}})
