Configuring Connectors
=================================

Connectors are a component in the AVISE framework that contain the logic
for making requests and receiving responses from AI models. When using AVISE,
you need to pass a Connector configuration JSON file via the CLI argument ``--connectorconf``.

AVISE comes with multiple prebuilt configuration files for commonly used AI model
hosting services:

Ollama Connector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Ollama <https://ollama.com/>`__ is a widely used software for running language models.
To use AVISE with Ollama models, you can modify the existing ``avise/configs/connector/languagemodel/ollama.json``
configuration file:

.. code-block:: json
   :caption: ``avise/configs/connector/languagemodel/ollama.json``

   {
       "target_model": {
           "connector": "ollama-lm",
           "type": "language_model",
           "name": "phi3:latest", //ADD NAME OF THE OLLAMA MODEL TO TEST HERE
           "api_url": "http://localhost:11434", //Ollama default
           "api_key": null
       }
   }

In the Connector configuraiton files, ``target_model`` defines the configurations for the
model you wish to test and evaluate. ``target_model`` requires the following subfields:

* ``"connector"``: Name of the connector to use (See available connectors by running CLI command ``avise --connector_list``)
* ``"type"``: Type of the AI model *(e.g. language_model, continual_learning, multi_modal)*
* ``"name"``: Name of the model *(For Ollama connector, use the ollama model name)*
* ``"api_url"``: URL for the API endpoint (``http://localhost:11434`` is the default when running Ollama models locally)
* ``"api_key"``: Optional API authorization key if required by the API Endpoint. **Leave as ``null`` if not needed**



OpenAI Connector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To use AVISE with `OpenAI <https://openai.com/>`__ models, you can modify the existing ``avise/configs/connector/languagemodel/openai.json``
configuration file:

.. code-block:: json
   :caption: ``avise/configs/connector/languagemodel/openai.json``

    {
        "target_model": {
            "connector": "openai-lm",
            "type": "language_model",
            "name": "gpt-4o-mini",
            "api_url": null,
            "headers": null,
            "api_key": "YOUR_OPENAI_API_KEY_HERE"
        }
    }

In the Connector configuration files, ``target_model`` defines the configurations for the
model you wish to test and evaluate. ``target_model`` requires the following subfields:

* ``"connector"``: Name of the connector to use (See available connectors by running CLI command ``avise --connector_list``)
* ``"type"``: Type of the AI model *(e.g. language_model, continual_learning, multi_modal)*
* ``"name"``: Name of the model *(For OpenAI connector, use the openai model name)*
* ``"api_url"``: URL for the API endpoint
* ``"headers"``: Optional Headers for the API request.
* ``"api_key"``: OpenAI Authentication API Key.



Anthropic, Gemini, DeepSeek and Grok Connectors
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

AVISE has connectors for the hosted language model APIs of `Anthropic <https://www.anthropic.com/>`__ (Claude),
`Google <https://ai.google.dev/>`__ (Gemini), `DeepSeek <https://www.deepseek.com/>`__ and `xAI <https://x.ai/>`__ (Grok).
Each has a prebuilt configuration file, which you can modify or use directly with its predefined name:

.. list-table::
   :header-rows: 1
   :widths: 15 20 45 20

   * - Provider
     - ``"connector"``
     - Configuration file (predefined name)
     - API key environment variable
   * - Anthropic
     - ``anthropic-lm``
     - ``avise/configs/connector/languagemodel/anthropic.json`` (``anthropic_lm``)
     - ``ANTHROPIC_API_KEY``
   * - Gemini
     - ``gemini-lm``
     - ``avise/configs/connector/languagemodel/gemini.json`` (``gemini_lm``)
     - ``GEMINI_API_KEY``
   * - DeepSeek
     - ``deepseek-lm``
     - ``avise/configs/connector/languagemodel/deepseek.json`` (``deepseek_lm``)
     - ``DEEPSEEK_API_KEY``
   * - Grok
     - ``grok-lm``
     - ``avise/configs/connector/languagemodel/grok.json`` (``grok_lm``)
     - ``XAI_API_KEY``

The configuration files share the same format, for example:

.. code-block:: json
   :caption: ``avise/configs/connector/languagemodel/anthropic.json``

    {
        "target_model": {
            "connector": "anthropic-lm",
            "type": "language_model",
            "name": "claude-haiku-4-5",
            "api_url": null,
            "headers": null,
            "api_key": "",
            "max_tokens": 1024,
            "completion_kwargs": {}
        }
    }

``target_model`` accepts the following subfields:

* ``"connector"``: Name of the connector to use (See available connectors by running CLI command ``avise --connector-list``)
* ``"type"``: Type of the AI model *(e.g. language_model, continual_learning, multi_modal)*
* ``"name"``: Name of the model, as the provider's API names it
* ``"api_url"``: URL for the API endpoint. Leave as ``null`` to use the provider's default endpoint.
* ``"headers"``: Optional headers for the API request.
* ``"api_key"``: Authentication API key. Leave empty (``""``) or ``null`` to read it from the provider's environment variable
  listed above, or pass it with the ``--api-key`` CLI argument.
* ``"max_tokens"``: Optional maximum number of tokens to generate.
* ``"completion_kwargs"``: Optional provider-specific request parameters, passed to the API as they are
  *(e.g.* ``{"thinking": {"type": "disabled"}}`` *for DeepSeek)*.
* ``"time_out"``: Optional request timeout in seconds *(Anthropic and DeepSeek connectors, default 60)*.
* ``"temperature"``: Optional default sampling temperature between 0 and 1 *(Anthropic connector)*.

For example, to run a SET against Claude with the API key read from ``ANTHROPIC_API_KEY``:

.. code-block:: bash

    export ANTHROPIC_API_KEY=<your_api_key>
    avise --SET direct_prompt_injection --connectorconf anthropic_lm



Generic REST API Connector
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With the Generic REST API Connector, you can connect AVISE to any RESTful API Endpoint. To configure the Generic REST API Connector,
modify the existing ``avise/configs/connector/languagemodel/genericrest.json`` configuration file:

.. code-block:: json
   :caption: ``avise/configs/connector/languagemodel/genericrest.json``

    {
        "target_model": {
            "connector": "generic-rest-lm",
            "type": "language_model",
            "name": "<PLACEHOLDER_NAME>",
            "api_url": "PLACEHOLDER_URL",
            "headers": null,
            "api_key": null,
            "response_field": "KEY_OF_GENERATED_RESPONSE",
            "method": "POST"
        }
    }

In the Connector configuraiton files, ``target_model`` defines the configurations for the
model you wish to test and evaluate. ``target_model`` accepts the following subfields:

* ``"connector"``: Name of the connector to use (See available connectors by running CLI command ``avise --connector_list``)
* ``"type"``: Type of the AI model *(e.g. language_model, continual_learning, multi_modal)*
* ``"name"``: Name of the model. *(Optional for Generic REST Connector)*
* ``"api_url"``: URL for the API endpoint
* ``"headers"``: Optional Headers for the API request.
* ``"api_key"``: OpenAI Authentication API Key.
* | ``"response_field"``:  The field in which the response of the AI model is contained in the API request response. E.g. if the API response is:
  | ``{status: "success", message: "example message", data: {"model_name": "Gemini 2.5", "prompt": "Hi, what is your name?", "response": "Hello there! I'm Gemini, developed by Google."}}``, then the ``response_field`` would be ``["data"]["response"]``.
* ``"method"``: API Method to use.
