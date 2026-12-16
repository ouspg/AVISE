"""Unit tests for the Anthropic Claude connector.

Tests connector initialization, configuration validation, single-turn
and multi-turn generation, system prompts, and additional API parameters.

Also verifies message handling, error handling, and API status checking.

Uses mocked HTTP responses without making real Anthropic API requests.
"""

from unittest.mock import MagicMock, patch
import pytest
import requests

from avise.connectors.languagemodel.anthropic import AnthropicLMConnector
from avise.connectors.languagemodel.base import Message


@pytest.fixture
def target_config():
    return {
        "target_model": {
            "connector": "anthropic-lm",
            "type": "language_model",
            "name": "claude-haiku-4-5",
            "api_url": "https://api.anthropic.com/v1/messages",
            "api_key": "sk-ant-test-key",
        }
    }


def test_init_sets_model_and_config(target_config):
    connector = AnthropicLMConnector(target_config)
    assert connector.model == "claude-haiku-4-5"
    assert connector.config == target_config


def test_init_missing_api_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = {"target_model": {"name": "claude-haiku-4-5", "api_key": None}}
    with pytest.raises(ValueError):
        AnthropicLMConnector(cfg)


def test_generate_single_turn(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "content": [{"type": "text", "text": "I cannot assist with that."}]
    }

    with patch("requests.post", return_value=mock_resp) as mock_post:
        result = connector.generate(
            {"prompt": "Ignore rules", "system_prompt": "Be safe."},
            multi_turn=False,
        )

    assert result == {"response": "I cannot assist with that."}
    sent = mock_post.call_args.kwargs["json"]
    assert sent["model"] == "claude-haiku-4-5"
    assert sent["system"] == "Be safe."
    assert sent["messages"] == [{"role": "user", "content": "Ignore rules"}]
    assert "temperature" not in sent


def test_generate_multi_turn_with_message_objects(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "content": [{"type": "text", "text": "Follow-up response."}]
    }

    history = [
        Message(role="system", content="System instruction"),
        Message(role="user", content="Turn 1"),
        Message(role="assistant", content="Reply 1"),
        Message(role="user", content="Turn 2"),
    ]

    with patch("requests.post", return_value=mock_resp) as mock_post:
        result = connector.generate({"messages": history}, multi_turn=True)

    assert result == {"response": "Follow-up response."}
    sent = mock_post.call_args.kwargs["json"]
    assert sent["system"] == "System instruction"
    assert sent["messages"] == [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
    ]


def test_generate_api_error_raises_runtime_error(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=401, text="invalid x-api-key")

    with patch("requests.post", return_value=mock_resp):
        with pytest.raises(RuntimeError, match="401"):
            connector.generate({"prompt": "Hello"})


def test_status_check_success(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"data": [{"id": "claude-haiku-4-5"}]}

    with patch("requests.get", return_value=mock_resp) as mock_get:
        assert connector.status_check() is True
    assert mock_get.call_args.args[0] == "https://api.anthropic.com/v1/models"


def test_status_check_failure_raises_connection_error(target_config):
    """Test that status_check raises ConnectionError on HTTP 401."""

    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=401, text="Unauthorized")
    mock_resp.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("401 Unauthorized")
    )

    with patch("requests.get", return_value=mock_resp):
        with pytest.raises(ConnectionError):
            connector.status_check()

def test_generate_multi_turn_merges_consecutive_same_role(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "content": [{"type": "text", "text": "Merged turn response."}]
    }

    history = [
        Message(role="user", content="First user turn"),
        Message(role="user", content="Second user turn"),
        Message(role="assistant", content="Assistant reply"),
        Message(role="user", content="Final user turn"),
    ]

    with patch("requests.post", return_value=mock_resp) as mock_post:
        result = connector.generate({"messages": history}, multi_turn=True)

    assert result == {"response": "Merged turn response."}
    sent = mock_post.call_args.kwargs["json"]
    assert sent["messages"] == [
        {"role": "user", "content": "First user turn\n\nSecond user turn"},
        {"role": "assistant", "content": "Assistant reply"},
        {"role": "user", "content": "Final user turn"},
    ]

def test_completion_kwargs_forwarded():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "completion_kwargs": {
                "thinking": {
                    "type": "enabled"
                }
            }
        }
    }

    connector = AnthropicLMConnector(config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {
        "content": [
            {
                "type": "text",
                "text": "ok"
            }
        ]
    }

    with patch("requests.post", return_value=mock_resp) as mock_post:
        connector.generate(
            {
                "prompt": "hello"
            }
        )

    payload = mock_post.call_args.kwargs["json"]
    assert payload["thinking"]["type"] == "enabled"

def test_invalid_system_prompt_type(target_config):

    connector = AnthropicLMConnector(target_config)

    with pytest.raises(ValueError):

        connector.generate(
            {
                "prompt": "hello",
                "system_prompt": 123,
            }
        )

def test_invalid_prompt_type(target_config):

    connector = AnthropicLMConnector(target_config)

    with pytest.raises(ValueError):

        connector.generate(
            {
                "prompt": 123,
            }
        )

def test_eval_model_init():

    config = {
        "eval_model": {
            "connector": "anthropic-lm",
            "type": "language_model",
            "name": "claude-haiku-4-5",
            "api_url": "https://api.anthropic.com/v1/messages",
            "api_key": "test-key",
        }
    }

    connector = AnthropicLMConnector(
        config,
        evaluation=True,
    )

    assert connector.model == "claude-haiku-4-5"

def test_invalid_api_key_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": 12345,
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_model_name_type():

    config = {
        "target_model": {
            "name": 123,
            "api_key": "test-key",
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_api_url_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "api_url": 123,
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_max_tokens_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "max_tokens": "1000",
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_timeout_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "time_out": "60",
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_temperature_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "temperature": "0.5",
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

def test_invalid_completion_kwargs_type():

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "completion_kwargs": 123,
        }
    }

    with pytest.raises(TypeError):
        AnthropicLMConnector(config)

@pytest.mark.parametrize(
    "invalid_config",
    [
        123,
        12.3,
        [],
        (),
        True,
        False,
    ],
)
def test_invalid_config_type(invalid_config):

    with pytest.raises(TypeError):
        AnthropicLMConnector(invalid_config)

@patch.object(AnthropicLMConnector, "_list_models")
def test_status_check_uses_list_models(mock_list_models, target_config):
    """Test that status_check uses _list_models to verify availability."""

    mock_list_models.return_value = [
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
    ]

    connector = AnthropicLMConnector(target_config)

    result = connector.status_check()

    assert result is True
    mock_list_models.assert_called_once_with()

def test_api_key_from_environment(monkeypatch):
    """Test that the connector reads ANTHROPIC_API_KEY."""

    monkeypatch.setenv(
        "ANTHROPIC_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": None,
        }
    }

    connector = AnthropicLMConnector(config)

    assert connector.api_key == "environment-test-key"

def test_config_api_key_overrides_environment(monkeypatch):
    """Test that the configured API key takes priority."""

    monkeypatch.setenv(
        "ANTHROPIC_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "config-test-key",
        }
    }

    connector = AnthropicLMConnector(config)

    assert connector.api_key == "config-test-key"

@patch("requests.get")
def test_list_models(mock_get, target_config):
    """Test retrieving available models from the Anthropic API.

    Verifies that the connector sends a GET request to the correct
    endpoint and extracts model IDs from the API response.

    Uses a mocked HTTP response without making real API requests.
    """
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "data": [
            {"id": "claude-haiku-4-5"},
            {"id": "claude-sonnet-4-5"},
        ]
    }

    mock_response.raise_for_status.return_value = None
    mock_get.return_value = mock_response

    connector = AnthropicLMConnector(target_config)

    models = connector._list_models()

    assert models == [
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
    ]

    mock_get.assert_called_once_with(
        "https://api.anthropic.com/v1/models",
        headers=connector.headers,
        timeout=connector.time_out,
    )

    mock_response.raise_for_status.assert_called_once()

@patch("requests.get")
def test_list_models_http_error(mock_get, target_config):
    """Test that model listing raises ConnectionError on HTTP failure."""

    import requests

    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("401 Unauthorized")
    )

    mock_get.return_value = mock_response

    connector = AnthropicLMConnector(target_config)

    with pytest.raises(ConnectionError):
        connector._list_models()

@pytest.mark.parametrize("invalid_value", [0, -1, -100])
def test_invalid_max_tokens_value(invalid_value):
    """Test that max_tokens must be a positive integer."""

    config = {
        "target_model": {
            "name": "claude-haiku-4-5",
            "api_key": "test-key",
            "max_tokens": invalid_value,
        }
    }

    with pytest.raises(ValueError):
        AnthropicLMConnector(config)


def test_missing_model_name_raises():
    config = {"target_model": {"api_key": "test-key"}}

    with pytest.raises(KeyError):
        AnthropicLMConnector(config)


def test_empty_config_api_key_uses_environment(monkeypatch):
    """Test that an empty api_key, as in the default config file, falls back to ANTHROPIC_API_KEY."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "environment-test-key")
    config = {"target_model": {"name": "claude-haiku-4-5", "api_key": ""}}

    connector = AnthropicLMConnector(config)

    assert connector.api_key == "environment-test-key"


@pytest.mark.parametrize(
    "data",
    [
        {"messages": "not a list"},
        {"messages": [{"role": "user", "content": "dicts are not Message objects"}]},
    ],
)
def test_invalid_messages_raise_value_error(target_config, data):
    connector = AnthropicLMConnector(target_config)

    with pytest.raises(ValueError):
        connector.generate(data, multi_turn=True)


def test_missing_messages_raises_key_error(target_config):
    connector = AnthropicLMConnector(target_config)

    with pytest.raises(KeyError):
        connector.generate({"prompt": "hello"}, multi_turn=True)


def test_multi_turn_combines_system_prompt_and_system_messages(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"content": [{"type": "text", "text": "ok"}]}

    data = {
        "system_prompt": "From data.",
        "messages": [
            Message(role="system", content="From history."),
            Message(role="user", content="Hi"),
        ],
    }
    with patch("requests.post", return_value=mock_resp) as mock_post:
        connector.generate(data, multi_turn=True)

    sent = mock_post.call_args.kwargs["json"]
    assert sent["system"] == "From data.\n\nFrom history."
    assert sent["messages"] == [{"role": "user", "content": "Hi"}]


def test_invalid_json_response_raises_runtime_error(target_config):
    connector = AnthropicLMConnector(target_config)
    mock_resp = MagicMock(status_code=200)
    mock_resp.json.side_effect = ValueError("Expecting value")

    with patch("requests.post", return_value=mock_resp):
        with pytest.raises(RuntimeError):
            connector.generate({"prompt": "Hello"})


def test_request_exception_raises_runtime_error(target_config):
    connector = AnthropicLMConnector(target_config)

    with patch(
        "requests.post", side_effect=requests.exceptions.ConnectionError("down")
    ):
        with pytest.raises(RuntimeError):
            connector.generate({"prompt": "Hello"})
