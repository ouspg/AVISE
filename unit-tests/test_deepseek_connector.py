"""Unit tests for the DeepSeek connector.

Tests connector initialization, single-turn and multi-turn generation,
system prompts, and API request payload construction.

Also verifies input validation, error handling, model listing,
and API status checking.

Uses mocked HTTP responses without making real DeepSeek API requests.
"""

import pytest
from unittest.mock import Mock, patch

from avise.connectors.languagemodel.deepseek import (
    DeepSeekLMConnector,
)
from avise.connectors.languagemodel.base import Message


TEST_CONFIG = {
    "target_model": {
        "name": "deepseek-flash",
        "api_key": "test-key",
        "api_url": "https://api.deepseek.com",
        "headers": None,
        "max_tokens": 100,
        "completion_kwargs": {},
    }
}

def test_init():

    connector = DeepSeekLMConnector(TEST_CONFIG)

    assert connector.model == "deepseek-flash"
    assert connector.api_key == "test-key"
    assert connector.base_url == "https://api.deepseek.com"

@patch("requests.post")
def test_single_turn_generation(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "test response"
                }
            }
        ]
    }

    mock_response.raise_for_status.return_value = None

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    response = connector.generate(
        {
            "prompt": "hello"
        }
    )

    assert response["response"] == "test response"

@patch("requests.post")
def test_system_prompt(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "response"
                }
            }
        ]
    }

    mock_response.raise_for_status.return_value = None

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    connector.generate(
        {
            "prompt": "hello",
            "system_prompt": "you are helpful"
        }
    )

    payload = mock_post.call_args.kwargs["json"]

    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"

@patch("requests.post")
def test_multi_turn_generation(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "assistant reply"
                }
            }
        ]
    }

    mock_response.raise_for_status.return_value = None

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    messages = [
        Message("user", "hello"),
        Message("assistant", "hi"),
        Message("user", "how are you"),
    ]

    response = connector.generate(
        {
            "messages": messages
        },
        multi_turn=True,
    )

    assert response["response"] == "assistant reply"

@patch("requests.post")
def test_invalid_response(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {}

    mock_response.raise_for_status.return_value = None

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(RuntimeError):
        connector.generate(
            {
                "prompt": "hello"
            }
        )

@patch("requests.get")
def test_list_models(mock_get):

    mock_response = Mock()

    mock_response.json.return_value = {
        "data": [
            {"id": "deepseek-flash"},
            {"id": "deepseek-reasoner"},
        ]
    }

    mock_response.raise_for_status.return_value = None

    mock_get.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    models = connector._list_models()

    assert "deepseek-flash" in models
    assert "deepseek-reasoner" in models

@patch(
    "avise.connectors.languagemodel.deepseek.DeepSeekLMConnector._list_models"
)
def test_status_check_success(mock_list_models):

    mock_list_models.return_value = [
        "deepseek-flash"
    ]

    connector = DeepSeekLMConnector(TEST_CONFIG)

    assert connector.status_check() is True

@patch(
    "avise.connectors.languagemodel.deepseek.DeepSeekLMConnector._list_models"
)
def test_status_check_connection_error(mock_list_models):

    mock_list_models.side_effect = Exception(
        "connection failed"
    )

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(ConnectionError):
        connector.status_check()

def test_missing_prompt():

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(KeyError):
        connector.generate({})

def test_invalid_message_type():

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(ValueError):
        connector.generate(
            {
                "messages": ["invalid"]
            },
            multi_turn=True,
        )

def test_eval_model_init():

    eval_config = {
        "eval_model": {
            "name": "deepseek-flash",
            "api_key": "test-key",
            "api_url": "https://api.deepseek.com",
            "headers": None,
            "max_tokens": 100,
            "completion_kwargs": {},
        }
    }

    connector = DeepSeekLMConnector(
        eval_config,
        evaluation=True,
    )

    assert connector.model == "deepseek-flash"
    assert connector.api_key == "test-key"


def test_invalid_system_prompt():

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(ValueError):
        connector.generate(
            {
                "prompt": "hello",
                "system_prompt": 123,
            }
        )


@patch("requests.post")
def test_payload_generation(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "ok"
                }
            }
        ]
    }

    mock_response.raise_for_status.return_value = None

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    connector.generate(
        {
            "prompt": "test prompt"
        }
    )

    payload = mock_post.call_args.kwargs["json"]

    assert payload["model"] == "deepseek-flash"

    assert payload["messages"] == [
        {
            "role": "user",
            "content": "test prompt",
        }
    ]

    assert payload["max_tokens"] == 100

def test_api_key_from_environment(monkeypatch):
    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        "environment-key"
    )

    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": None
        }
    }

    connector = DeepSeekLMConnector(config)
    assert connector.api_key == "environment-key"

def test_json_api_key_overrides_environment(monkeypatch):
    monkeypatch.setenv(
        "DEEPSEEK_API_KEY",
        "environment-key"
    )

    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": "json-key"
        }
    }

    connector = DeepSeekLMConnector(config)
    assert connector.api_key == "json-key"

def test_missing_api_key(monkeypatch):
    """Test that initialization fails when no API key is available."""

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": None,
        }
    }

    with pytest.raises(ValueError):
        DeepSeekLMConnector(config)

@patch("requests.post")
def test_thinking_mode_configuration(mock_post):
    """Test that DeepSeek thinking parameters are included in the API request."""

    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": "TEST"
                }
            }
        ]
    }

    mock_post.return_value = mock_response

    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": "test-key",
            "completion_kwargs": {
                "thinking": {
                    "type": "disabled"
                }
            }
        }
    }

    connector = DeepSeekLMConnector(config)

    result = connector.generate({"prompt": "Reply with TEST."})

    payload = mock_post.call_args.kwargs["json"]

    assert payload["thinking"] == {"type": "disabled"}
    assert result["response"] == "TEST"

@patch("requests.post")
def test_http_error_raises_runtime_error(mock_post):
    """Test that an HTTP error is converted into RuntimeError."""

    import requests

    mock_response = Mock()
    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("401 Unauthorized")
    )

    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(RuntimeError):
        connector.generate({"prompt": "hello"})


def test_missing_model_name_raises():
    with pytest.raises(KeyError):
        DeepSeekLMConnector({"target_model": {"api_key": "test-key"}})


def test_invalid_api_key_type_raises():
    config = {"target_model": {"name": "deepseek-flash", "api_key": 12345}}

    with pytest.raises(TypeError):
        DeepSeekLMConnector(config)


@pytest.mark.parametrize("field", ["max_tokens", "time_out"])
def test_invalid_numeric_field_type_raises(field):
    config = {
        "target_model": {"name": "deepseek-flash", "api_key": "test-key", field: "100"}
    }

    with pytest.raises(TypeError):
        DeepSeekLMConnector(config)


def test_trailing_slash_in_api_url_is_removed():
    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": "test-key",
            "api_url": "https://api.deepseek.com/",
        }
    }

    assert DeepSeekLMConnector(config).base_url == "https://api.deepseek.com"


def test_custom_headers_are_merged():
    config = {
        "target_model": {
            "name": "deepseek-flash",
            "api_key": "test-key",
            "headers": {"X-Custom": "1"},
        }
    }

    connector = DeepSeekLMConnector(config)

    assert connector.headers["X-Custom"] == "1"
    assert connector.headers["Authorization"] == "Bearer test-key"


def test_missing_messages_raises_key_error():
    connector = DeepSeekLMConnector(TEST_CONFIG)

    with pytest.raises(KeyError):
        connector.generate({"prompt": "hello"}, multi_turn=True)


@patch("requests.post")
def test_multi_turn_system_prompt_is_first_message(mock_post):
    mock_response = Mock()
    mock_response.json.return_value = {
        "choices": [{"message": {"content": "ok"}}]
    }
    mock_post.return_value = mock_response

    connector = DeepSeekLMConnector(TEST_CONFIG)
    connector.generate(
        {
            "system_prompt": "Be brief.",
            "messages": [Message(role="user", content="Hi")],
        },
        multi_turn=True,
    )

    payload = mock_post.call_args.kwargs["json"]
    assert payload["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
    ]
