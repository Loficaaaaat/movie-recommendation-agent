from app.assistants.assistant_router import AssistantRouter
import streamlit as st
import pickle
import os

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_CHAT_HISTORY_DIR = os.path.join(_APP_DIR, "chat_history")
os.makedirs(_CHAT_HISTORY_DIR, exist_ok=True)

st.set_page_config(page_title="电影推荐助手", page_icon="🎬")
st.title("🎬 电影推荐助手")

# Sidebar: retrieval controls
with st.sidebar:
    st.header("⚙️ 检索设置")
    similarity_threshold = st.slider(
        "相似度阈值",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="仅展示相似度高于该阈值的电影，值越高匹配越严格。",
    )
    st.session_state["similarity_threshold"] = similarity_threshold

    st.divider()
    st.header("🎲 生成设置")
    sc_samples = st.slider(
        "采样次数 (Self-Consistency)",
        min_value=1,
        max_value=5,
        value=1,
        step=1,
        help="推荐时独立采样N次后投票聚合。次数越多结果越稳定，但耗时更长。",
    )
    st.session_state["sc_samples"] = sc_samples

    sc_temperature = st.slider(
        "Temperature",
        min_value=0.5,
        max_value=1.0,
        value=0.8,
        step=0.05,
        help="生成温度。0.8为实验最优值，越高越多样。",
    )
    st.session_state["sc_temperature"] = sc_temperature

    st.divider()
    if st.button("🔄 重新开始对话"):
        # Clear session state and pkl file
        pkl_path = os.path.join(_CHAT_HISTORY_DIR, "session_state.pkl")
        if os.path.exists(pkl_path):
            os.remove(pkl_path)
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


def display_feedback(message, index):
    increment = 0
    if message["role"] == "assistant":
        feedback_dict = {}
        with st.expander("点击提供反馈"):
            for feedback, label in [("Relevance", "相关性"), ("Quality", "质量"), ("Helpfulness", "有用性")]:
                feedback_key = f"{feedback}_{index}"
                if feedback_key not in st.session_state:
                    st.session_state[feedback_key] = ""
                feedback_dict[feedback] = st.text_input(
                    f"{label}反馈", key=feedback_key
                )
                if feedback_dict[feedback]:
                    message[feedback.lower() + "_feedback"] = feedback_dict[feedback]
        increment = 1
    return increment


if "messages" not in st.session_state:
    try:
        with open(os.path.join(_CHAT_HISTORY_DIR, "session_state.pkl"), "rb") as file:
            data = pickle.load(file)
            for key in ["messages", "assistant", "copied"]:
                if key in data.keys():
                    st.session_state[key] = data[key]
    except Exception:
        st.session_state.messages = []
        st.session_state.assistant = AssistantRouter("PreferenceAssistant")
        with st.chat_message("assistant"):
            full_response = st.session_state.assistant.get_assistant_response()
        st.session_state.messages.append(
            {"role": "assistant", "content": full_response}
        )
        st.session_state.copied = []
    st.rerun()
elif "messages" in st.session_state:
    try:
        with open(os.path.join(_CHAT_HISTORY_DIR, "session_state.pkl"), "wb") as file:
            states = {}
            for key in ["messages", "assistant", "copied"]:
                if key in st.session_state.keys():
                    states[key] = st.session_state[key]
            pickle.dump(states, file)
    except Exception:
        pass


def display_response(message, index=0):
    with st.chat_message(message["role"]):
        response = message["content"]
        st.markdown(response)
        return display_feedback(message, index)


index = 0
for message in st.session_state.messages:
    index += display_response(message, index)

# "快速生成推荐" button — skip remaining preference questions
_current_name = getattr(st.session_state.get("assistant"), "current_assistant", None)
_assistant_class = type(_current_name).__name__ if _current_name else ""
if _assistant_class in ("PreferenceAssistant",) and len(st.session_state.messages) >= 3:
    if st.button("⚡ 跳过提问，直接生成推荐"):
        with st.chat_message("assistant"):
            with st.status("🤖 正在整理你的偏好并生成推荐计划...", expanded=True) as status:
                st.write("📋 偏好助手 → 整理偏好清单")
                # Force checklist complete with what we have so far
                full_response = st.session_state.assistant.get_assistant_response(
                    "好的，我提供的信息足够了，请直接帮我生成推荐吧，不用再问了。"
                )
                status.update(label="✅ 已进入推荐阶段", state="complete")
        st.session_state.messages.append({"role": "assistant", "content": full_response})
        st.rerun()

if user_prompt := st.chat_input("告诉我你想看什么类型的电影..."):
    if user_prompt.lower() == "resume conversation":
        st.session_state.assistant.resume_conversation()
        user_prompt = None
        if (
            len(st.session_state.messages) > 0
            and st.session_state.messages[-1]["role"] == "assistant"
        ):
            st.session_state.messages.pop(-1)
    else:
        with st.chat_message("user"):
            st.markdown(user_prompt)
        st.session_state.messages.append({"role": "user", "content": user_prompt})

    with st.chat_message("assistant"):
        full_response = st.session_state.assistant.get_assistant_response(user_prompt)

    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.rerun()
