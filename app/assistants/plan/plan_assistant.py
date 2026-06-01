from app.assistants.assistant import Assistant
from app.config import client, model
import streamlit as st
from app.utils import get_text_response, stream_static_text, TEXT_CURSOR


class PlanAssistant(Assistant):
    """
    Auto-pilot plan assistant: generates a plan silently and
    immediately transitions to RecommenderAssistant.
    """

    def __init__(self, config_path, update_assistant, checklist):
        self.checklist = checklist
        super().__init__(config_path, update_assistant)
        self.function_dict = {}

    def initialize_instructions(self):
        return (
            f"{self.config['instructions']}\n"
            f"{self.config['available_tools']}\n"
            f"{self.config['example']}\n"
            f"用户偏好档案: {self.checklist}"
        )

    def get_assistant_response(self, user_message=None, conversation_history=None):
        """Auto-generate plan and transition to recommender without asking user."""
        st.write("📝 正在制定推荐计划...")

        # Generate plan via LLM
        plan = get_text_response(
            messages=[
                {"role": "system", "content": self.system_prompt + "\n请根据用户偏好直接输出一个简短的3步推荐计划，不需要征求用户意见。"},
                {"role": "user", "content": f"用户偏好：\n{self.checklist}"},
            ],
            max_tokens=512,
        )

        # Transition directly to RecommenderAssistant
        args = {"checklist": self.checklist, "plan": plan}
        self.update_assistant("RecommenderAssistant", args, new_thread=True)

        # Return empty — the router will detect the switch and get recommender's response
        return "", []
