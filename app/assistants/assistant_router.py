from app.assistants.profile import PreferenceAssistant
from app.assistants.plan import PlanAssistant
from app.assistants.recommender import RecommenderAssistant


class AssistantRouter:
    def __init__(self, name, args={}):
        self.conversation_history = []

        self.assistant_dict = {
            "PreferenceAssistant": [
                PreferenceAssistant,
                "app/assistants/profile/config.yml",
            ],
            "FollowUpAssistant": [
                PreferenceAssistant,
                "app/assistants/profile/config_follow_up.yml",
            ],
            "PlanAssistant": [PlanAssistant, "app/assistants/plan/config.yml"],
            "RecommenderAssistant": [
                RecommenderAssistant,
                "app/assistants/recommender/config.yml",
            ],
        }

        Assistant = self.assistant_dict[name][0]
        config_path = self.assistant_dict[name][1]
        self.current_assistant = Assistant(config_path, self.update_assistant, **args)

    def update_assistant(self, name, args, new_thread=False):
        Assistant = self.assistant_dict[name][0]
        config_path = self.assistant_dict[name][1]
        self.current_assistant = Assistant(config_path, self.update_assistant, **args)
        if new_thread:
            self.conversation_history = []

    def get_assistant_response(self, user_message: str = None):
        import streamlit as st

        _agent_labels = {
            "PreferenceAssistant": "📋 偏好采集助手",
            "PlanAssistant": "📝 推荐规划助手",
            "RecommenderAssistant": "🎯 推荐助手",
        }

        # Capture the current assistant BEFORE tool calls may switch it
        responding_assistant = self.current_assistant
        _label = _agent_labels.get(type(responding_assistant).__name__, "🤖 助手")

        # Open a "thinking" status container (shared via session_state for sub-assistants)
        thinking = st.status(f"{_label} 思考中...", expanded=True)
        thinking.write(f"当前Agent: {_label}")
        st.session_state["_thinking_container"] = thinking

        full_response, tool_outputs = (
            responding_assistant.get_assistant_response(
                user_message, self.conversation_history
            )
        )

        # Record user message in history
        if user_message:
            self.conversation_history.append({"role": "user", "content": user_message})

        if tool_outputs:
            # Check if assistant was switched by the tool call (e.g. checklist_update)
            assistant_switched = (self.current_assistant is not responding_assistant)

            if assistant_switched:
                new_assistant = self.current_assistant
                new_label = _agent_labels.get(type(new_assistant).__name__, "🤖 助手")
                thinking.write(f"🔄 切换到: **{new_label}**")

                new_response, new_tool_outputs = new_assistant.get_assistant_response(
                    None, []
                )
                if new_response:
                    full_response = new_response

                # Handle cascading switches (plan → recommender)
                if self.current_assistant is not new_assistant:
                    final_assistant = self.current_assistant
                    final_label = _agent_labels.get(type(final_assistant).__name__, "🤖 助手")
                    thinking.write(f"🔄 切换到: **{final_label}**")
                    thinking.write("🔍 正在搜索电影数据库...")
                    final_response, _ = final_assistant.get_assistant_response(
                        None, []
                    )
                    if final_response:
                        full_response = final_response

        # Close thinking container
        current_assistant = self.current_assistant
        current_label = _agent_labels.get(type(current_assistant).__name__, "🤖 助手")
        thinking.update(label=f"{current_label} 完成", state="complete", expanded=False)

        # Record assistant response in history
        if full_response:
            self.conversation_history.append({"role": "assistant", "content": full_response})

        return full_response

    def resume_conversation(self):
        # Keep only messages starting from the last user message
        while len(self.conversation_history) > 1 and self.conversation_history[-1]["role"] != "user":
            self.conversation_history.pop()
