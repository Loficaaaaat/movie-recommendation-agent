from app.assistants.assistant import Assistant
from app.config import client, model
from app.utils import get_text_response, stream_static_text, TEXT_CURSOR
import streamlit as st


class PreferenceAssistant(Assistant):
    def __init__(self, config_path, update_assistant, checklist=None):
        self.checklist = checklist
        super().__init__(config_path, update_assistant)
        self.function_dict = {
            "checklist_update": self.checklist_update,
        }
        self.init_message_sent = checklist is not None

    def initialize_instructions(self):
        if self.checklist is not None:
            check_list = self.checklist
        else:
            check_list = self.config["initial_checklist"]
        return self.config["instructions"] + "\n" + check_list

    def get_assistant_response(self, user_message=None, conversation_history=None):
        if user_message:
            return super().get_assistant_response(
                user_message=user_message, conversation_history=conversation_history
            )
        else:
            if not self.init_message_sent:
                self.init_message_sent = True
                return self.config["init_message"], []
            return super().get_assistant_response(conversation_history=conversation_history)

    def checklist_update(self, checklist: str):
        """Checklist done — skip follow-up, go straight to plan → recommend."""
        st.write("✅ 偏好收集完毕，正在生成推荐...")
        # Directly transition to PlanAssistant (which auto-transitions to Recommender)
        args = {"checklist": checklist}
        self.update_assistant("PlanAssistant", args)
        return "偏好已确认，开始推荐。"
