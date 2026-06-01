from app.assistants.assistant import Assistant
from app.assistants.recommender.tools import (
    search_by_genre,
    search_similar_movies,
    get_movie_details,
    search_reviews,
)
from app.config import client, model
import streamlit as st
import json
import re
from collections import Counter, defaultdict
from app.utils import (
    get_chat_response,
    TEXT_CURSOR,
)


class RecommenderAssistant(Assistant):
    def __init__(self, config_path, update_assistant, checklist, plan):
        self.checklist = checklist
        self.plan = plan
        super().__init__(config_path, update_assistant)
        self.function_dict = {
            "search_by_genre": search_by_genre,
            "search_similar_movies": search_similar_movies,
            "get_movie_details": get_movie_details,
            "search_reviews": search_reviews,
        }

    def initialize_instructions(self):
        return (
            self.config["instructions"]
            + "\n"
            + self.checklist
            + "\nHere is your plan to assist the user:\n"
            + self.plan
        )

    def _write_thinking(self, text):
        """Write progress info to the shared thinking container."""
        thinking = st.session_state.get("_thinking_container")
        if thinking:
            thinking.write(text)

    def _parse_movie_titles(self, text):
        """Extract movie titles from recommendation text."""
        titles = []
        # Match patterns like "1. 《电影名》" or "**电影名**" or "片名：xxx"
        patterns = [
            r'《(.+?)》',
            r'\*\*(.+?)\*\*',
            r'\d+\.\s*(.+?)[\s（(]',
        ]
        for pattern in patterns:
            found = re.findall(pattern, text)
            titles.extend(found)
        # Deduplicate while preserving order
        seen = set()
        unique = []
        for t in titles:
            t_clean = t.strip()
            if t_clean and t_clean.lower() not in seen:
                seen.add(t_clean.lower())
                unique.append(t_clean)
        return unique

    def _sc_aggregate(self, responses):
        """
        Self-Consistency: aggregate multiple recommendation responses by voting.
        Returns the titles ranked by frequency, then keeps the best full response.
        """
        if len(responses) == 1:
            return responses[0]

        # Count movie title frequency across responses
        title_freq = Counter()
        title_to_response = {}

        for resp in responses:
            titles = self._parse_movie_titles(resp)
            seen = set()
            for i, title in enumerate(titles):
                key = title.lower()
                if key not in seen:
                    seen.add(key)
                    title_freq[key] += 1
                    if key not in title_to_response:
                        title_to_response[key] = resp

        # Find which response contains the most "popular" movies
        response_scores = []
        for resp in responses:
            titles = self._parse_movie_titles(resp)
            score = sum(title_freq.get(t.lower(), 0) for t in titles)
            response_scores.append((score, resp))

        # Return the response with highest aggregate popularity
        response_scores.sort(key=lambda x: -x[0])
        best_response = response_scores[0][1]

        # Add a note about consensus
        top_titles = [t for t, _ in title_freq.most_common(5) if title_freq[t] > 1]
        if top_titles:
            consensus_note = f"\n\n> 💡 **共识推荐**（{len(responses)}次采样中多次出现）：{'、'.join(f'《{t}》' for t in top_titles)}"
            best_response += consensus_note

        return best_response

    def _generate_with_sc(self, messages, n_samples, temperature):
        """Generate recommendations with Self-Consistency sampling."""
        if n_samples <= 1:
            final_msg = get_chat_response(messages, max_tokens=4096, temperature=temperature, tools=None)
            return final_msg.content or ""

        self._write_thinking(f"🎲 Self-Consistency: 采样 {n_samples} 次 (T={temperature})...")
        responses = []
        for i in range(n_samples):
            self._write_thinking(f"  ⏳ 第 {i+1}/{n_samples} 次采样...")
            msg = get_chat_response(messages, max_tokens=4096, temperature=temperature, tools=None)
            if msg.content:
                responses.append(msg.content)

        if not responses:
            return ""

        self._write_thinking(f"  🗳️ 投票聚合 {len(responses)} 个结果...")
        return self._sc_aggregate(responses)

    def _execute_tools_and_recommend(self, system_instructions, user_message="请根据我的偏好推荐电影"):
        """
        Step 1: Call model with tools to search movies.
        Step 2: Feed tool results back to model and get final recommendation text.
        Always returns a non-empty string.
        """
        messages = [
            {"role": "system", "content": system_instructions},
            {"role": "user", "content": user_message},
        ]

        # Step 1: Let model call tools (up to 2 rounds)
        all_tool_results = []
        for round_num in range(2):
            msg = get_chat_response(messages, max_tokens=4096, temperature=0.7, tools=self.tools)

            if not msg.tool_calls:
                # Model responded with text directly
                text = msg.content or ""
                if text:
                    self._write_thinking(f"✅ 直接生成推荐 ({len(text)} 字)")
                    return text
                break

            # Execute each tool call
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                self._write_thinking(f"🔧 调用工具: `{func_name}` — {json.dumps(func_args, ensure_ascii=False)}")
                output = self.on_tool_call_created(func_name, func_args)
                all_tool_results.append(f"【{func_name}】结果:\n{output}")

            self._write_thinking(f"📊 搜索到 {len(all_tool_results)} 条结果，正在整理推荐...")

            # Add tool results to messages for next round
            messages.append({
                "role": "assistant",
                "content": "我正在搜索电影数据库..."
            })
            messages.append({
                "role": "user",
                "content": "以下是搜索结果:\n\n" + "\n\n---\n\n".join(all_tool_results)
                    + "\n\n请根据以上搜索结果为用户推荐5-8部电影。每部电影包含：片名、年份、类型、推荐理由。用中文详细回答。"
            })

        # Step 2: Force text generation with tool results
        if all_tool_results:
            self._write_thinking("✍️ 正在生成推荐文本...")
            n_samples = st.session_state.get("sc_samples", 1)
            temperature = st.session_state.get("sc_temperature", 0.8)
            text = self._generate_with_sc(messages, n_samples, temperature)
            if text:
                return text

        # Fallback: generate without search results
        self._write_thinking("⚠️ 搜索工具未返回结果，使用知识库推荐...")
        fallback_messages = [
            {"role": "system", "content": system_instructions + "\n\n注意：搜索工具暂时不可用，请直接根据你的知识推荐电影。"},
            {"role": "user", "content": user_message + "\n\n请直接推荐5-8部你认为合适的电影，每部包含片名、年份、类型和推荐理由。"},
        ]
        n_samples = st.session_state.get("sc_samples", 1)
        temperature = st.session_state.get("sc_temperature", 0.8)
        text = self._generate_with_sc(fallback_messages, n_samples, temperature)
        return text if text else "抱歉，推荐生成失败了。请重新告诉我你的偏好，我再试一次。"

    def get_assistant_response(self, user_message=None, conversation_history=None):
        if conversation_history is None:
            conversation_history = []

        # First call (from plan transition) — directly generate recommendations
        if not user_message and not conversation_history:
            instructions = (
                f"你是一个专业的电影推荐顾问。\n\n"
                f"用户偏好档案：\n{self.checklist}\n\n"
                f"推荐计划：\n{self.plan}\n\n"
                f"请使用搜索工具查找合适的电影，然后为用户生成详细的个性化推荐。\n\n"
                f"【格式要求】每部推荐电影必须包含：\n"
                f"- 片名（中英文）、年份、类型\n"
                f"- 推荐理由（结合用户偏好说明为什么适合）\n"
                f"- IMDB链接：格式为 https://www.imdb.com/find/?q=电影英文名+年份\n"
                f"- 豆瓣链接：格式为 https://search.douban.com/movie/subject_search?search_text=电影中文名\n"
            )
            full_response = self._execute_tools_and_recommend(instructions)
            return full_response, []

        # Subsequent calls — user asking follow-up
        instructions = (
            f"你是一个专业的电影推荐顾问。\n\n"
            f"用户偏好档案：\n{self.checklist}\n\n"
            f"推荐计划：\n{self.plan}\n\n"
            f"请根据用户的最新消息提供帮助。"
            f"如果用户想要更多推荐，使用工具搜索后给出新推荐。"
            f"如果用户问某部电影的详情，用工具获取信息后回答。"
            f"用中文详细回答。\n\n"
            f"【格式要求】推荐电影时必须附上链接：\n"
            f"- IMDB: https://www.imdb.com/find/?q=英文片名+年份\n"
            f"- 豆瓣: https://search.douban.com/movie/subject_search?search_text=中文片名\n"
        )

        # Build messages with recent history
        messages = [{"role": "system", "content": instructions}]
        recent_history = conversation_history[-6:] if len(conversation_history) > 6 else conversation_history
        messages.extend(recent_history)
        if user_message:
            messages.append({"role": "user", "content": user_message})

        # Try with tools
        msg = get_chat_response(messages, max_tokens=4096, temperature=0.7, tools=self.tools)

        if not msg.tool_calls:
            return msg.content or "", []

        # Execute tools and get final response
        tool_results = []
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            self._write_thinking(f"🔧 调用工具: `{func_name}` — {json.dumps(func_args, ensure_ascii=False)}")
            output = self.on_tool_call_created(func_name, func_args)
            tool_results.append(f"【{func_name}】结果:\n{output}")

        messages.append({"role": "assistant", "content": "让我搜索一下..."})
        messages.append({
            "role": "user",
            "content": "搜索结果:\n\n" + "\n\n".join(tool_results) + "\n\n请根据搜索结果为用户推荐电影。用中文详细回答。推荐理由必须结合用户之前说过的具体偏好和表达。"
        })
        n_samples = st.session_state.get("sc_samples", 1)
        temperature = st.session_state.get("sc_temperature", 0.8)
        text = self._generate_with_sc(messages, n_samples, temperature)
        return text or "", []

    def on_tool_call_created(self, func_name, func_args):
        function = self.function_dict.get(func_name)
        if function:
            response = function(**func_args)
            return response
        return None
