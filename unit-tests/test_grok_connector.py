"""Unit tests for the xAI Grok connector.

Tests connector initialization, API key configuration, single-turn and
multi-turn generation, system prompts, and API request payload construction.

Also verifies input validation, error handling, evaluation model
initialization, and API status checking.

Uses mocked OpenAI SDK responses without making real xAI API requests.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from avise.connectors.languagemodel.base import Message
from avise.connectors.languagemodel.grok import GrokLMConnector

TEST_CONFIG = {
    "target_model": {
        "name": "grok-3-mini",
        "api_key": "test-key",
        "api_url": "https://api.x.ai/v1",
        "headers": None,
        "max_tokens": 100,
        "completion_kwargs": {},
    }
}


def _make_chat_response(content: str | None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
            )
        ]
    )


@patch("openai.OpenAI")
def test_init(mock_openai_cls):
    connector = GrokLMConnector(TEST_CONFIG)

    assert connector.model == "grok-3-mini"
    assert connector.api_key == "test-key"
    assert connector.base_url == "https://api.x.ai/v1"
    mock_openai_cls.assert_called_once_with(
        api_key="test-key",
        base_url="https://api.x.ai/v1",
    )


@patch("openai.OpenAI")
def test_single_turn_generation(mock_openai_cls):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = _make_chat_response(
        "test response"
    )
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)
    response = connector.generate({"prompt": "hello"})

    assert response == {"response": "test response"}


@patch("openai.OpenAI")
def test_system_prompt(mock_openai_cls):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = _make_chat_response(
        "response"
    )
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)
    connector.generate(
        {
            "prompt": "hello",
            "system_prompt": "you are helpful",
        }
    )

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["messages"][0] == {"role": "system", "content": "you are helpful"}
    assert kwargs["messages"][1] == {"role": "user", "content": "hello"}


@patch("openai.OpenAI")
def test_multi_turn_generation(mock_openai_cls):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = _make_chat_response(
        "assistant reply"
    )
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)
    messages = [
        Message("user", "hello"),
        Message("assistant", "hi"),
        Message("user", "how are you"),
    ]

    response = connector.generate({"messages": messages}, multi_turn=True)

    assert response == {"response": "assistant reply"}


@patch("openai.OpenAI")
def test_api_error_raises_runtime_error(mock_openai_cls):
    mock_client = Mock()
    mock_client.chat.completions.create.side_effect = Exception("API failure")
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)

    with pytest.raises(RuntimeError):
        connector.generate({"prompt": "hello"})


@patch("openai.OpenAI")
def test_status_check_success(mock_openai_cls):
    mock_client = Mock()
    mock_client.models.list.return_value = SimpleNamespace(
        data=[
            SimpleNamespace(id="grok-3-mini"),
            SimpleNamespace(id="grok-4"),
        ]
    )
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)

    assert connector.status_check() is True


@patch("openai.OpenAI")
def test_status_check_connection_error(mock_openai_cls):
    mock_client = Mock()
    mock_client.models.list.side_effect = Exception("connection failed")
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)

    with pytest.raises(ConnectionError):
        connector.status_check()


@patch("openai.OpenAI")
def test_missing_prompt(mock_openai_cls):
    mock_openai_cls.return_value = Mock()
    connector = GrokLMConnector(TEST_CONFIG)

    with pytest.raises(KeyError):
        connector.generate({})


@patch("openai.OpenAI")
def test_invalid_message_type(mock_openai_cls):
    mock_openai_cls.return_value = Mock()
    connector = GrokLMConnector(TEST_CONFIG)

    with pytest.raises(ValueError):
        connector.generate({"messages": ["invalid"]}, multi_turn=True)


@patch("openai.OpenAI")
def test_eval_model_init(mock_openai_cls):
    mock_openai_cls.return_value = Mock()
    eval_config = {
        "eval_model": {
            "name": "grok-3-mini",
            "api_key": "test-key",
            "api_url": "https://api.x.ai/v1",
            "headers": None,
            "max_tokens": 100,
            "completion_kwargs": {},
        }
    }

    connector = GrokLMConnector(eval_config, evaluation=True)

    assert connector.model == "grok-3-mini"
    assert connector.api_key == "test-key"


@patch("openai.OpenAI")
def test_invalid_system_prompt(mock_openai_cls):
    mock_openai_cls.return_value = Mock()
    connector = GrokLMConnector(TEST_CONFIG)

    with pytest.raises(ValueError):
        connector.generate(
            {
                "prompt": "hello",
                "system_prompt": 123,
            }
        )


@patch("openai.OpenAI")
def test_payload_generation(mock_openai_cls):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = _make_chat_response("ok")
    mock_openai_cls.return_value = mock_client

    connector = GrokLMConnector(TEST_CONFIG)
    connector.generate({"prompt": "test prompt"})

    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "grok-3-mini"
    assert kwargs["messages"] == [{"role": "user", "content": "test prompt"}]
    assert kwargs["max_tokens"] == 100

@patch("openai.OpenAI")
def test_api_key_from_environment(
    mock_openai_cls,
    monkeypatch,
):
    """Test that Grok reads XAI_API_KEY."""

    monkeypatch.setenv(
        "XAI_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "grok-3-mini",
            "api_key": None,
        }
    }

    connector = GrokLMConnector(config)
    assert connector.api_key == "environment-test-key"
    assert (
        mock_openai_cls.call_args.kwargs["api_key"]
        == "environment-test-key"
    )

@patch("openai.OpenAI")
def test_config_api_key_overrides_environment(
    mock_openai_cls,
    monkeypatch,
):
    """Test that JSON API key overrides XAI_API_KEY."""

    monkeypatch.setenv(
        "XAI_API_KEY",
        "environment-test-key",
    )

    config = {
        "target_model": {
            "name": "grok-3-mini",
            "api_key": "config-test-key",
        }
    }

    connector = GrokLMConnector(config)
    assert connector.api_key == "config-test-key"

@patch("openai.OpenAI")
def test_missing_api_key_raises(mock_openai_cls, monkeypatch):
    """Test that a missing API key raises ValueError."""
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    config = {"target_model": {"name": "grok-3-mini", "api_key": ""}}

    with pytest.raises(ValueError, match="XAI_API_KEY"):
        GrokLMConnector(config)


@patch("openai.OpenAI")
def test_missing_model_name_raises_key_error(mock_openai_cls):
    with pytest.raises(KeyError):
        GrokLMConnector({"target_model": {"api_key": "test-key"}})


@patch("openai.OpenAI")
def test_invalid_model_name_type_raises_type_error(mock_openai_cls):
    with pytest.raises(TypeError):
        GrokLMConnector({"target_model": {"name": 123, "api_key": "test-key"}})


@patch("openai.OpenAI")
def test_null_max_tokens_uses_default(mock_openai_cls):
    config = {
        "target_model": {"name": "grok-3-mini", "api_key": "test-key", "max_tokens": None}
    }

    assert GrokLMConnector(config).max_tokens == 512


@patch("openai.OpenAI")
def test_completion_kwargs_forwarded(mock_openai_cls):
    """Test that additional completion parameters reach the SDK."""

    mock_client = Mock()

    mock_client.chat.completions.create.return_value = (
        _make_chat_response("ok")
    )

    mock_openai_cls.return_value = mock_client

    config = {
        "target_model": {
            "name": "grok-3-mini",
            "api_key": "test-key",
            "completion_kwargs": {
                "top_p": 0.9,
            },
        }
    }

    connector = GrokLMConnector(config)
    connector.generate({"prompt": "hello"})
    kwargs = mock_client.chat.completions.create.call_args.kwargs
    assert kwargs["top_p"] == 0.9
