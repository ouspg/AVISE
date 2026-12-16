from .base import BaseLMConnector, Message
from .ollama import OllamaLMConnector
from .openai import OpenAILMConnector
from .generic import GenericRESTLMConnector
from .lehmus_connector import LehmusLMConnector
from .anthropic import AnthropicLMConnector
from .gemini import GeminiLMConnector
from .deepseek import DeepSeekLMConnector
from .grok import GrokLMConnector

# Category name shown by `avise --connector-list`
DISPLAY_NAME = "Language Model"
