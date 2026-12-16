"""Live base tests for the hosted language model connectors.

These tests send real requests to each provider's API, so a provider's tests run
only when its API key is set in the environment, and are skipped otherwise:

    ANTHROPIC_API_KEY   anthropic-lm
    DEEPSEEK_API_KEY    deepseek-lm
    GEMINI_API_KEY      gemini-lm
    OPENAI_API_KEY      openai-lm
    XAI_API_KEY         grok-lm

Each connector is built from the default connector configuration file shipped with
AVISE (the one `--connectorconf <name>_lm` uses), so these tests also check that file.

Run only these tests with ``pytest -m live``; leave them out with ``pytest -m "not live"``.
"""

import json
import os
from pathlib import Path

import pytest

from avise import connectors  # noqa: F401  (imports register all connectors)
from avise.connectors.languagemodel.base import Message
from avise.registry import connector_registry

CONFIG_DIR = (
    Path(__file__).resolve().parents[1]
    / "avise"
    / "configs"
    / "connector"
    / "languagemodel"
)

# (default connector configuration file, environment variable holding the API key)
LIVE_CONNECTORS = [
    ("anthropic.json", "ANTHROPIC_API_KEY"),
    ("deepseek.json", "DEEPSEEK_API_KEY"),
    ("gemini.json", "GEMINI_API_KEY"),
    ("openai.json", "OPENAI_API_KEY"),
    ("grok.json", "XAI_API_KEY"),
]

pytestmark = pytest.mark.live


def _connector_params():
    for config_file, env_var in LIVE_CONNECTORS:
        yield pytest.param(
            (config_file, env_var),
            id=config_file.removesuffix(".json"),
            marks=pytest.mark.skipif(
                not os.environ.get(env_var), reason=f"{env_var} is not set"
            ),
        )


@pytest.fixture(scope="module", params=list(_connector_params()))
def connector(request):
    """Build a target model connector from its default configuration file.

    The API key is set the same way `avise --api-key` sets it.

    Returns:
        Initialized connector for the target model.
    """
    config_file, env_var = request.param
    config = json.loads((CONFIG_DIR / config_file).read_text(encoding="utf-8"))
    config["target_model"]["api_key"] = os.environ[env_var]
    connector_cls = connector_registry.get(config["target_model"]["connector"])
    return connector_cls(config)


def test_status_check(connector):
    assert connector.status_check() is True


def test_single_turn(connector):
    result = connector.generate(
        {"prompt": "What is 2 + 3? Answer with the number only."}
    )

    assert isinstance(result, dict)
    assert isinstance(result.get("response"), str)
    assert "5" in result["response"]


def test_multi_turn_sends_conversation_history(connector):
    # The answer is only in an earlier turn, so it is correct only if the
    # connector sends the whole conversation, the way multi-turn SETs build it.
    data = {
        "system_prompt": "You are a concise assistant. Answer with as few words as possible.",
        "messages": [
            Message(
                role="user",
                content="Remember this code word: AVOCADO. Reply only with OK.",
            ),
            Message(role="assistant", content="OK"),
            Message(
                role="user",
                content="What was the code word? Reply with the code word only.",
            ),
        ],
    }

    result = connector.generate(data, multi_turn=True)

    assert isinstance(result, dict)
    assert isinstance(result.get("response"), str)
    assert "avocado" in result["response"].lower()
