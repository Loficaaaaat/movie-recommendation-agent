from app.utils import load_config, populate_tools, stream_static_text, get_chat_response
from app.config import client, model
import json
import streamlit as st
from abc import ABC, abstractmethod
from app.utils import TEXT_CURSOR


class Assistant(ABC):
    def __init__(self, config_path, update_assistant):
        self.config = load_config(config_path)
        self.function_dict = {}
        self.update_assistant = update_assistant
        self.tools = populate_tools(self.config)
        self.system_prompt = self.initialize_instructions()
        self.visualizations = []

    @abstractmethod
    def initialize_instructions(self):
        pass

    def call_model(self, messages):
        """
        Call the model with tool support.
        Returns (full_response, tool_calls).
        """
        msg = get_chat_response(
            messages,
            max_tokens=2048,
            temperature=0.7,
            tools=self.tools,
        )

        # Check for tool calls
        if msg.tool_calls:
            return "", msg.tool_calls

        full_response = msg.content or ""
        return full_response, []

    def get_assistant_response(self, user_message=None, conversation_history=None):
        """
        Get response from the model.
        conversation_history: list of message dicts [{"role": ..., "content": ...}]
        """
        if conversation_history is None:
            conversation_history = []

        messages = [{"role": "system", "content": self.system_prompt}]
        messages += conversation_history

        if user_message:
            messages.append({"role": "user", "content": user_message})

        full_response, tool_calls = self.call_model(messages)

        # Process tool calls
        tool_outputs = []
        if tool_calls:
            for tool_call in tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                output = self.on_tool_call_created(func_name, func_args)
                tool_outputs.append({
                    "name": func_name,
                    "output": output if output else "Success!",
                })

        return full_response, tool_outputs

    def respond_to_tool_output(self, conversation_history, tool_outputs):
        """
        Send tool results back to the model for a follow-up response.
        """
        messages = [{"role": "system", "content": self.system_prompt}]
        messages += conversation_history

        # Add tool results as a system message
        tool_results_text = "\n\n**Tool Results:**\n"
        for tool_output in tool_outputs:
            tool_results_text += f"- {tool_output['name']}: {tool_output['output']}\n"
        messages.append({"role": "system", "content": tool_results_text})

        full_response, _ = self.call_model(messages)
        return full_response

    def on_tool_call_created(self, func_name, func_args):
        function = self.function_dict.get(func_name)
        if function:
            response = function(**func_args)
            return response
        return None
