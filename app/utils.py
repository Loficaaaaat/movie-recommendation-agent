from app.config import client, model
import yaml
import time
import json
import streamlit as st

TEXT_CURSOR = "▕"


def load_config(path):
    """
    This function loads the config file.
    """
    with open(path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def populate_tools(config):
    """
    Build OpenAI-compatible tools list from config.
    """
    tools = []
    if "available_functions" not in config.keys():
        return None
    for tool_name, tool_meta_data in config["available_functions"].items():
        tool = {
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool_meta_data["description"],
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": tool_meta_data.get("required", []),
                },
            },
        }
        if tool_meta_data.get("parameters"):
            for param_name, param_meta_data in tool_meta_data["parameters"].items():
                tool["function"]["parameters"]["properties"][param_name] = {
                    "type": param_meta_data["type"],
                    "description": param_meta_data["description"],
                }
        tools.append(tool)
    return tools


def get_chat_response(messages, max_tokens=256, temperature=0.7, tools=None):
    """Get a chat response from the API."""
    kwargs = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message


def get_text_response(messages, max_tokens=256, temperature=0.7):
    """Get a simple text response."""
    msg = get_chat_response(messages, max_tokens=max_tokens, temperature=temperature)
    return msg.content or ""


def create_text_stream(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.08)


def stream_static_text(text):
    stream_text = create_text_stream(text)
    st.write_stream(stream_text)


def get_conversation_summary(messages, summary_instructions="**Please summarize the previous conversation in a few sentences.**", max_tokens=512):
    """
    This function returns a summary of the conversation.
    """
    messages = messages + [{"role": "system", "content": summary_instructions}]
    response = get_text_response(messages, max_tokens=max_tokens)
    return response


def retry_on_generation_error(messages, response, possible_actions, exact_match=False):
    """
    This function retries the generation if the response is not in the list of possible actions.
    """
    max_retries = 5
    retries = 0
    if exact_match:
        while response not in possible_actions and retries < max_retries:
            response = get_text_response(messages, temperature=1)
            retries += 1
    else:
        while not any([action in response for action in possible_actions]) and retries < max_retries:
            response = get_text_response(messages, temperature=1)
            retries += 1
    return response


def get_response_with_retries(messages, possible_actions, max_tokens=256, temperature=0.7, exact_match=False):
    response = get_text_response(messages, max_tokens=max_tokens, temperature=temperature)
    return retry_on_generation_error(messages, response, possible_actions, exact_match=exact_match)
