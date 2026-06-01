# -*- coding: utf-8 -*-
"""
叙事驱动电影推荐系统 (Narrative-Driven Movie Recommendation)
---------------------------------------------------------------
输入  : OCG_movie_296.json        — 296 条测试样本
候选池: movie_titles.csv          — 7928 部 IMDB 电影（movie_id;movie_title）
输出  : results/rec_results_*.json — 每条 query 的推荐结果 + 评测指标
        results/rec_results_*.csv  — 同上，便于 Excel 查看
        results/metrics_summary_*.json — 全局指标汇总
        results/error_log_*.csv    — 调用失败记录

评测指标 : Precision@K / Recall@K / NDCG@K  (K = 1, 5, 10)
"""

import os, re, json, csv, time, math, logging, itertools
from datetime import datetime
from typing import Optional
from rapidfuzz import process as fuzz_process, fuzz
from openai import OpenAI

# ──────────────────────────────────────────────
# 0.  可配置区（修改这里即可）
# ──────────────────────────────────────────────
try:
    from api_config import *          # API_KEY / BASE_URL / MODEL_NAME / ...
except ImportError:
    API_KEY       = "sk-2f0499a51e4a48ba9f82662f6d39de89"
    BASE_URL      = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    MODEL_NAME    = "qwen3.6-max-preview"       # 或 qwen-turbo / qwen-max 等
    REQUEST_TIMEOUT  = 60
    RATE_LIMIT_DELAY = 1.0
    API_KEYS      = []                # 多 key 轮询时填入列表

INPUT_JSON   = "./OCG_movie_296.json"
CANDIDATE_CSV = "./movie_titles.csv"   # movie_id;movie_title
OUTPUT_DIR   = "./results"

# 使用哪个 Prompt 策略: "zero_shot" | "few_shot" | "cot"
PROMPT_STRATEGY = "cot"

# 评测时模糊匹配阈值（0~100），低于此分数视为未命中
FUZZY_THRESHOLD = 85

# 评测 K 值列表
EVAL_K = [1, 5, 10]

# 每隔多少条保存一次临时进度
SAVE_EVERY = 10

# ──────────────────────────────────────────────
# 1.  错误处理（完整保留原框架）
# ──────────────────────────────────────────────
class FatalAPIError(Exception):
    pass

ERROR_POLICY = {
    'pause_and_wait': {
        'Arrearage':                '账号欠费，请充值后按 Enter 继续',
        'invalid_api_key':          'API Key 无效，请检查后按 Enter 继续',
        'InvalidApiKey':            'API Key 无效，请检查后按 Enter 继续',
        'AccessDenied.Unpurchased': '未开通百炼服务，请在控制台开通后按 Enter 继续',
        'FreeTierOnly':             '免费额度耗尽且开启了「用完即停」，请关闭后按 Enter 继续',
        'Model.AccessDenied':       '无权限调用该模型，请检查后按 Enter 继续',
    },
    'auto_retry': {
        'Throttling':               ('触发限流，等待 {wait}s 后自动重试', 30),
        'Throttling.RateQuota':     ('调用频率超限，等待 {wait}s 后重试', 60),
        'Throttling.AllocationQuota': ('Token 超限，等待 {wait}s 后重试', 60),
        'limit_requests':           ('频率超限，等待 {wait}s 后重试', 30),
        'insufficient_quota':       ('Token 超限，等待 {wait}s 后重试', 60),
    },
    'transient_retry': {
        'InternalError':            ('服务内部错误，等待 {wait}s 后重试', 10),
        'SystemError':              ('系统错误，等待 {wait}s 后重试', 15),
        'RequestTimeOut':           ('请求超时，等待 {wait}s 后重试', 20),
        'ServiceUnavailableError':  ('服务暂不可用，等待 {wait}s 后重试', 20),
    },
}
MAX_AUTO_RETRIES = 3

def _extract_error_code(e: Exception) -> dict:
    http_status = getattr(e, 'status_code', None)
    code    = getattr(e, 'code',    '') or ''
    etype   = getattr(e, 'type',    '') or ''
    message = str(e)
    if http_status is None:
        m = re.search(r'\b(400|401|403|404|429|500|502|503)\b', message)
        if m:
            http_status = int(m.group(1))
    return {"http_status": http_status, "code": code, "type": etype, "message": message}

def _match_policy(ei: dict) -> tuple:
    hs  = ei.get("http_status")
    err = f"{ei.get('code')}|{ei.get('type')}|{ei.get('message')}"
    if hs in [400, 401, 403]:
        return ('pause_and_wait', f'HTTP_{hs}', f'HTTP {hs} 错误，请检查配置后按 Enter 继续', 0)
    if hs == 429:
        return ('auto_retry',     'HTTP_429',   '请求过于频繁，等待 {wait}s 后重试', 30)
    if hs in [500, 502, 503]:
        return ('transient_retry',f'HTTP_{hs}', '服务异常（{wait}s 后重试）', 10)
    for key, msg in ERROR_POLICY['pause_and_wait'].items():
        if key.lower() in err.lower():
            return ('pause_and_wait', key, msg, 0)
    for key, (tmpl, wait) in ERROR_POLICY['auto_retry'].items():
        if key.lower() in err.lower():
            return ('auto_retry', key, tmpl, wait)
    for key, (tmpl, wait) in ERROR_POLICY['transient_retry'].items():
        if key.lower() in err.lower():
            return ('transient_retry', key, tmpl, wait)
    return ('unknown', '', '', 0)

# ──────────────────────────────────────────────
# 2.  API 客户端（多 key 轮询）
# ──────────────────────────────────────────────
_key_cycle = None

def _build_key_cycle():
    keys = globals().get('API_KEYS', [])
    return itertools.cycle(keys if keys else [globals().get('API_KEY', 'YOUR_API_KEY')])

def get_next_client() -> OpenAI:
    global _key_cycle
    if _key_cycle is None:
        _key_cycle = _build_key_cycle()
    return OpenAI(api_key=next(_key_cycle), base_url=BASE_URL)

def call_llm(system_prompt: str, user_content: str, sample_id: int) -> tuple[Optional[str], Optional[object]]:
    retries = 0
    while True:
        try:
            client = get_next_client()
            resp   = client.chat.completions.create(
                model      = MODEL_NAME,
                messages   = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user",   "content": user_content},
                ],
                timeout    = REQUEST_TIMEOUT,
                extra_body = {"enable_thinking": False},  # 关闭 Qwen3 思考链，避免 <think> 污染 JSON 解析
            )
            return resp.choices[0].message.content.strip(), resp.usage
        except Exception as e:
            ei = _extract_error_code(e)
            policy, key, msg_tmpl, wait = _match_policy(ei)
            if policy == 'pause_and_wait':
                print(f"\n{'='*60}\n[致命错误] 样本 {sample_id} | {key}\n{msg_tmpl}\n原始错误: {e}\n{'='*60}")
                logging.critical(f"致命错误: {key} | {e}")
                raise FatalAPIError(f"{key} | {e}")
            elif policy in ('auto_retry', 'transient_retry'):
                retries += 1
                if retries > MAX_AUTO_RETRIES:
                    print(f"  [放弃] 样本 {sample_id} 重试 {MAX_AUTO_RETRIES} 次后仍失败，跳过。")
                    logging.warning(f"样本 {sample_id} 最终失败: {e}")
                    return None, None
                wait_actual = wait * retries
                print(f"  [{policy}] {msg_tmpl.format(wait=wait_actual)} (第 {retries}/{MAX_AUTO_RETRIES} 次)")
                time.sleep(wait_actual)
            else:
                print(f"\n[未知致命错误] {e}")
                logging.critical(f"未知致命错误: {e}")
                raise FatalAPIError(str(e))

# ──────────────────────────────────────────────
# 3.  Prompt 模板（三策略，直接内嵌，无需外部文件）
# ──────────────────────────────────────────────
SYSTEM_ZERO_SHOT = """You are a professional movie recommendation expert. Given a user's narrative request, recommend movies from your knowledge that have confirmed IMDB records.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text whatsoever
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)"
   Correct: "Mulholland Dr. (2001)", "The Dark Knight (2008)"
   Wrong: any non-English title, missing year, or wrong format.Use the most common standard IMDB English title.
4. year (integer) must exactly match the year in parentheses in title
5. Do not recommend TV series, web shorts, or any film you are uncertain actually exists
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {
      "rank": 1,
      "title": "Original English Title (year)",
      "year": YYYY,
      "reason": "one-sentence reason that specifically addresses the user's narrative request"
    }
  ]
}"""

USER_ZERO_SHOT = """User's Reddit movie recommendation request:

\"\"\"{query}\"\"\"

Recommend 10 movies that best match this narrative request. Output strictly in the specified JSON format."""


SYSTEM_FEW_SHOT = """You are a movie recommendation system. Given a user's narrative request, recommend 10 movies that best match it.

[MANDATORY OUTPUT RULES]
1. Output only valid JSON, no extra text
2. Recommend exactly 10 movies
3. title must strictly follow: "Original English Title (release year)"
   Correct: "Persona (1966)", "Inland Empire (2006)"
   Wrong: any non-English title, missing year, or wrong format.Use the most common standard IMDB English title.
4. year integer must exactly match the year in parentheses in title
5. Only recommend films with confirmed IMDB records;do not recommend TV series, web shorts, or films you are uncertain about
6. Never fabricate movies
7. Do NOT recommend movies explicitly mentioned in the user's request
8. Do NOT recommend any films released in or after 2020.

[OUTPUT FORMAT]
{
  "recommendations": [
    {"rank": 1, "title": "Original English Title (year)", "year": YYYY, "reason": "one-sentence reason"}
  ]
}"""

USER_FEW_SHOT = """[Example 1]
User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure — the foundational text of identity-dissolution cinema."},
    {"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative where reality and fiction completely collapse."},
    {"rank": 3, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman descends into extreme psychological and physical extremity — dark and highly artistic."},
    {"rank": 4, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid descent into madness hidden within everyday suburban life."},
    {"rank": 5, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear — suffocating and relentless."},
    {"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative, ethereal and deeply unsettling."},
    {"rank": 7, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution in this surrealist horror landmark."},
    {"rank": 8, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in the fashion world — stylized and tense."},
    {"rank": 9, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity disintegrates — psychological thriller in animated form."},
    {"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction — surreal sci-fi meets psychological horror."}
  ]
}

[Example 2]
User request: "I love 80s sci-fi like Battle Beyond the Stars (1980) and Trancers (1984) — imaginative, futuristic stories."

Output:
{
  "recommendations": [
    {"rank": 1, "title": "Electric Dreams (1984)", "year": 1984, "reason": "Warm 80s sci-fi about technology and human connection, brimming with period futurism."},
    {"rank": 2, "title": "Dreamscape (1984)", "year": 1984, "reason": "Mind-invasion meets future tech — imaginative 80s sci-fi at its most inventive."},
    {"rank": 3, "title": "The Ice Pirates (1984)", "year": 1984, "reason": "Space adventure with humor — quintessential low-budget 80s sci-fi energy."},
    {"rank": 4, "title": "Miracle Mile (1988)", "year": 1988, "reason": "Pre-apocalyptic tension on the eve of nuclear war — a Cold War sci-fi standout."},
    {"rank": 5, "title": "The Final Countdown (1980)", "year": 1980, "reason": "Time travel meets military sci-fi — distinctively 80s in tone and ambition."},
    {"rank": 6, "title": "Spacehunter: Adventures in the Forbidden Zone (1983)", "year": 1983, "reason": "Classic 80s space opera adventure with wild imagination."},
    {"rank": 7, "title": "Krull (1983)", "year": 1983, "reason": "Fantasy-sci-fi hybrid epic adventure — uniquely 80s in its genre-blending."},
    {"rank": 8, "title": "Lifeforce (1985)", "year": 1985, "reason": "Alien invasion and apocalyptic stakes — a Tobe Hooper 80s sci-fi spectacle."},
    {"rank": 9, "title": "Runaway (1984)", "year": 1984, "reason": "Robot-crime thriller reflecting 80s anxieties about future technology."},
    {"rank": 10, "title": "Enemy Mine (1985)", "year": 1985, "reason": "Humanist exploration through interstellar war — a gem of 80s thoughtful sci-fi."}
  ]
}

[New Request]
User request: \"\"\"{query}\"\"\"

Recommend 10 movies. Output strictly in the specified format."""


SYSTEM_COT = """You are a professional recommendation agent purpose-built for Narrative-Driven Movie Recommendation.

[ROLE]
- Deep parsing of narrative intent in free-form user requests (emotional tone, genre, protagonist archetype, plot structure)
- Mapping subjective narrative needs to matchable objective movie features
- Improving recommendation accuracy through explicit reasoning chains

[MANDATORY OUTPUT RULES — violations cause evaluation failure]
1. Output only valid JSON at the end, nothing else
2. Recommend exactly 10 movies, no more, no less
3. title must strictly follow: "Original English Title (release year)".
   Correct: "Persona (1966)", "The Dark Knight (2008)", "Mulholland Dr. (2001)"
   Wrong: "Mulholland Drive", "dark knight (2008)", any non-English title.Use standard IMDB naming formats.
4. year (integer) must exactly match the year in parentheses in title
5. Candidate pool check: only recommend films with confirmed IMDB records; replace uncertain ones
6. Do not recommend TV series, miniseries, web shorts, or documentary series
7. Never fabricate movies
8. Do NOT recommend movies explicitly mentioned in the user's request
9. Do NOT recommend any films released in or after 2020."""

USER_COT = """[Complete Reasoning Example]

User request: "I really enjoy Mulholland Dr. (2001) and Black Swan (2010). I am drawn to narratives featuring young women in intense, often unhinged circumstances exploring the weirder aspects of life and art, with a surrealist edge."

Step 1 | Narrative Decomposition
• Emotional tone: disorientation, psychological pressure, uncanny aesthetics
• Genre signals: psychological thriller, surrealism, art-house cinema (implicit)
• Protagonist archetype: young woman at the edge of identity crisis or reality collapse
• Narrative structure: identity dissolution arc, blurred line between reality and hallucination
• Anti-preferences: mainstream commercial cinema, straightforward linear narrative

Step 2 | Deep Intent
The user needs female identity-dissolution narratives wrapped in surrealist aesthetics.

Step 3 | Candidate Reasoning (internal check)
Strong match: Persona, Inland Empire, Repulsion, 3 Women, Perfect Blue — all confirmed IMDB ✓
Medium match: Antichrist, Le locataire, Suspiria, The Neon Demon, Altered States — all confirmed IMDB ✓
Format check: all titles follow "Original English Title (year)" ✓

Output:
{
  "intent_summary": "User needs female identity-dissolution narratives wrapped in surrealist aesthetics",
  "key_signals": {
    "tone": "disorientation, psychological pressure, uncanny aesthetics",
    "genre": ["psychological thriller", "surrealism", "art-house"],
    "protagonist_archetype": "young woman on the edge of identity crisis",
    "narrative_structure": "identity dissolution, blurred reality-hallucination boundary",
    "anti_preferences": ["mainstream commercial cinema", "linear narrative"]
  },
  "recommendations": [
    {"rank": 1, "title": "Persona (1966)", "year": 1966, "reason": "Two women's identities gradually merge under psychological pressure — the foundational text of identity-dissolution cinema."},
    {"rank": 2, "title": "Inland Empire (2006)", "year": 2006, "reason": "Lynch's labyrinthine identity-loss narrative where reality and fiction dissolve."},
    {"rank": 3, "title": "Repulsion (1965)", "year": 1965, "reason": "An isolated woman fractures under hallucination and fear — oppressive and relentlessly uncanny."},
    {"rank": 4, "title": "Antichrist (2009)", "year": 2009, "reason": "A woman in extreme psychological extremity — dark, highly stylized, uncompromising."},
    {"rank": 5, "title": "Le locataire (1976)", "year": 1976, "reason": "Polanski's paranoid identity-loss as an ordinary man slides into collapse within everyday space."},
    {"rank": 6, "title": "3 Women (1977)", "year": 1977, "reason": "Altman's dreamlike identity-exchange narrative — elusive, ethereal, quietly disturbing."},
    {"rank": 7, "title": "Perfect Blue (1997)", "year": 1997, "reason": "An idol-turned-actress's identity shatters alongside reality — psychological thriller in animated form."},
    {"rank": 8, "title": "Suspiria (1977)", "year": 1977, "reason": "A young woman enters a dark artistic institution — the surrealist horror visual landmark."},
    {"rank": 9, "title": "The Neon Demon (2016)", "year": 2016, "reason": "Beauty and destruction among young women in fashion — alienation rendered in hyper-stylized form."},
    {"rank": 10, "title": "Altered States (1980)", "year": 1980, "reason": "Consciousness exploration and self-deconstruction — surreal sci-fi meets psychological horror."}
  ],
  "confidence_note": null
}

━━━━━━━━━━━━━━━━━━━━━━━━━━━
[New Request]

User request: \"\"\"{query}\"\"\"

Follow these steps, then output ONLY the final JSON:

Step 1 | Narrative Decomposition
Extract: emotional tone / genre signals / protagonist archetype / narrative structure / anti-preferences

Step 2 | Deep Intent
One sentence summarizing the user's core emotional need.

Step 3 | Candidate Reasoning (internal, not output)
• 12–15 candidates, mark strong/medium match
• Pool check: confirmed IMDB records only — replace uncertain ones
• Format pre-check: all titles in "Original English Title (year)" format
• Remove anti-preference conflicts; keep Top 10

Output ONLY the following JSON, nothing else:
{
  "intent_summary": "one sentence capturing the user's deep intent",
  "key_signals": {
    "tone": "...",
    "genre": ["...", "..."],
    "protagonist_archetype": "...",
    "narrative_structure": "...",
    "anti_preferences": ["...", "..."]
  },
  "recommendations": [
    {
      "rank": 1,
      "title": "Original English Title (year)",
      "year": YYYY,
      "reason": "one sentence tied to the user's deep intent"
    }
  ],
  "confidence_note": "state interpretive assumption if ambiguous, otherwise null"
}"""


PROMPTS = {
    "zero_shot": (SYSTEM_ZERO_SHOT, USER_ZERO_SHOT),
    "few_shot":  (SYSTEM_FEW_SHOT,  USER_FEW_SHOT),
    "cot":       (SYSTEM_COT,       USER_COT),
}

# ──────────────────────────────────────────────
# 4.  输出解析（JSON 提取 + 格式校验）
# ──────────────────────────────────────────────
def extract_json_block(raw: str) -> Optional[str]:
    """从模型输出中提取最外层 JSON 对象。"""
    # 先剔除 Qwen3 / QwQ 的思考链（即使 enable_thinking=False 也可能残留）
    raw = re.sub(r'<think>.*?</think>', '', raw, flags=re.DOTALL)
    raw = re.sub(r'```(?:json)?\s*', '', raw).strip().rstrip('`').strip()
    # 找到第一个 { 和对应的最后一个 }
    start = raw.find('{')
    if start == -1:
        return None
    depth, end = 0, -1
    for i, ch in enumerate(raw[start:], start):
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                end = i
                break
    return raw[start:end + 1] if end != -1 else None


def parse_recommendations(raw_output: str) -> tuple[list[dict], str, dict]:
    """
    解析模型输出，返回 (recommendations_list, parse_status)
    parse_status: "ok" | "partial" | "failed"
    """
    if not raw_output:
        return [], "failed", {}

    json_str = extract_json_block(raw_output)
    if not json_str:
        return [], "failed", {}

    try:
        obj = json.loads(json_str)
    except json.JSONDecodeError:
        # 宽松修复：替换 Python 风格 None/True/False
        json_str = json_str.replace('None', 'null').replace('True', 'true').replace('False', 'false')
        try:
            obj = json.loads(json_str)
        except json.JSONDecodeError:
            return [], "failed", {}

    recs = obj.get("recommendations", [])
    if not isinstance(recs, list):
        return [], "failed", {}

    cleaned = []
    for item in recs:
        if not isinstance(item, dict):
            continue
        title  = str(item.get("title", "")).strip()
        year   = item.get("year")
        rank   = item.get("rank", len(cleaned) + 1)
        reason = str(item.get("reason", "")).strip()

        # 格式校验：必须含 (YYYY)
        if not re.search(r'\(\d{4}\)', title):
            # 尝试用 year 字段补全
            if year and re.match(r'^\d{4}$', str(year)):
                title = f"{title} ({year})"
            else:
                continue   # 格式无法修复，丢弃

        # year 字段归一化
        if not year:
            m = re.search(r'\((\d{4})\)', title)
            if m:
                year = int(m.group(1))

        cleaned.append({
            "rank":   int(rank),
            "title":  title,
            "year":   int(year) if year else None,
            "reason": reason,
        })

    # 保留附加字段（intent_summary / key_signals 等，仅 CoT 版有）
    extra = {k: v for k, v in obj.items() if k != "recommendations"}

    status = "ok" if len(cleaned) == 10 else ("partial" if cleaned else "failed")
    return cleaned, status, extra


# ──────────────────────────────────────────────
# 5.  候选池加载 + 模糊匹配对齐
# ──────────────────────────────────────────────
def load_candidate_pool(csv_path: str) -> tuple[dict, list]:
    """
    返回:
      pool_dict  : {movie_title_lower: movie_title_original}
      pool_list  : [movie_title_original, ...]  (用于 rapidfuzz)
    """
    pool_dict, pool_list = {}, []
    with open(csv_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';')
        for row in reader:
            title = row.get('movie_title', '').strip()
            if title:
                pool_dict[title.lower()] = title
                pool_list.append(title)
    return pool_dict, pool_list


def align_title(predicted: str, pool_dict: dict, pool_list: list,
                threshold: int = FUZZY_THRESHOLD) -> Optional[str]:
    """
    将 LLM 输出的片名对齐到候选池。
    1. 精确匹配（大小写不敏感）
    2. rapidfuzz token_sort_ratio 模糊匹配
    返回对齐后的标准片名，或 None（未命中）
    """
    pred_lower = predicted.lower().strip()
    # 精确
    if pred_lower in pool_dict:
        return pool_dict[pred_lower]
    # 模糊
    result = fuzz_process.extractOne(predicted, pool_list,
                                     scorer=fuzz.token_sort_ratio)
    if result and result[1] >= threshold:
        return result[0]
    return None


# ──────────────────────────────────────────────
# 6.  评测指标计算
# ──────────────────────────────────────────────
def precision_at_k(predicted: list[str], ground_truth: set[str], k: int) -> float:
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / k if k > 0 else 0.0

def recall_at_k(predicted: list[str], ground_truth: set[str], k: int) -> float:
    if not ground_truth:
        return 0.0
    hits = sum(1 for t in predicted[:k] if t in ground_truth)
    return hits / len(ground_truth)

def ndcg_at_k(predicted: list[str], ground_truth: set[str], k: int) -> float:
    dcg = sum(
        (1 / math.log2(i + 2)) for i, t in enumerate(predicted[:k]) if t in ground_truth
    )
    ideal_hits = min(k, len(ground_truth))
    idcg = sum(1 / math.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0

def compute_metrics(aligned_titles: list[str], ground_truth: list[str],
                    ks: list[int]) -> dict:
    gt_set = set(t.lower() for t in ground_truth)
    pred_lower = [t.lower() for t in aligned_titles]
    metrics = {}
    for k in ks:
        metrics[f"precision@{k}"] = round(precision_at_k(pred_lower, gt_set, k), 4)
        metrics[f"recall@{k}"]    = round(recall_at_k(pred_lower, gt_set, k), 4)
        metrics[f"ndcg@{k}"]      = round(ndcg_at_k(pred_lower, gt_set, k), 4)
    return metrics


# ──────────────────────────────────────────────
# 7.  错误日志
# ──────────────────────────────────────────────
def log_error(error_log_path: str, sample_idx: int, query: str,
              stage: str, error_msg: str):
    file_exists = os.path.exists(error_log_path)
    with open(error_log_path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sample_idx', 'query_snippet',
                                               'stage', 'error'])
        if not file_exists:
            writer.writeheader()
        writer.writerow({
            'sample_idx':    sample_idx,
            'query_snippet': query[:120].replace('\n', ' '),
            'stage':         stage,
            'error':         error_msg[:300],
        })


# ──────────────────────────────────────────────
# 8.  结果保存（JSON + CSV 双格式）
# ──────────────────────────────────────────────
def save_results(results: list[dict], run_tag: str, status: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = f"rec_results_{run_tag}_{len(results)}samples_{status}"

    # — JSON（主存储，结构完整）
    json_path = os.path.join(OUTPUT_DIR, f"{stem}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # — CSV（扁平化，便于 Excel / pandas 分析）
    csv_path = os.path.join(OUTPUT_DIR, f"{stem}.csv")
    flat_rows = []
    for r in results:
        base = {
            "sample_idx":     r["sample_idx"],
            "query_snippet":  r["query"][:100].replace('\n', ' '),
            "strategy":       r["strategy"],
            "parse_status":   r["parse_status"],
            "n_recommended":  r["n_recommended"],
            "n_gt":           r["n_gt"],
        }
        # 指标扁平化
        for k_v, v in r.get("metrics", {}).items():
            base[k_v] = v
        # 推荐列表扁平化（最多 10 条）
        for rec in r.get("recommendations", []):
            base[f"rec_{rec['rank']}_title"]   = rec["title"]
            base[f"rec_{rec['rank']}_aligned"]  = rec.get("aligned_title", "")
            base[f"rec_{rec['rank']}_hit"]      = rec.get("is_hit", False)
            base[f"rec_{rec['rank']}_reason"]   = rec.get("reason", "")
        flat_rows.append(base)

    if flat_rows:
        import csv as _csv
        all_keys = list(flat_rows[0].keys())
        with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = _csv.DictWriter(f, fieldnames=all_keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(flat_rows)

    print(f"\n结果已保存:\n  JSON → {json_path}\n  CSV  → {csv_path}")
    return json_path, csv_path


def save_metrics_summary(results: list[dict], run_tag: str):
    """计算并保存全局指标汇总。"""
    valid = [r for r in results if r.get("metrics")]
    if not valid:
        print("无有效结果，跳过指标汇总。")
        return

    summary = {"run_tag": run_tag, "n_total": len(results),
                "n_valid": len(valid), "strategy": PROMPT_STRATEGY}

    for k in EVAL_K:
        for metric in ("precision", "recall", "ndcg"):
            key = f"{metric}@{k}"
            vals = [r["metrics"][key] for r in valid if key in r.get("metrics", {})]
            summary[f"avg_{key}"] = round(sum(vals) / len(vals), 4) if vals else 0.0

    summary["parse_ok"]      = sum(1 for r in results if r["parse_status"] == "ok")
    summary["parse_partial"] = sum(1 for r in results if r["parse_status"] == "partial")
    summary["parse_failed"]  = sum(1 for r in results if r["parse_status"] == "failed")

    path = os.path.join(OUTPUT_DIR, f"metrics_summary_{run_tag}.json")
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n===== 全局指标汇总 =====")
    for k in EVAL_K:
        p = summary[f"avg_precision@{k}"]
        r = summary[f"avg_recall@{k}"]
        n = summary[f"avg_ndcg@{k}"]
        print(f"  @{k:2d}  P={p:.4f}  R={r:.4f}  NDCG={n:.4f}")
    print(f"解析: ok={summary['parse_ok']}  partial={summary['parse_partial']}  failed={summary['parse_failed']}")
    print(f"汇总已保存 → {path}")


# ──────────────────────────────────────────────
# 9.  主处理流程
# ──────────────────────────────────────────────
def process_all(samples: list[dict], pool_dict: dict, pool_list: list,
                run_tag: str, start_from: int = 0) -> list[dict]:
    """
    逐条调用 LLM，解析输出，对齐候选池，计算指标。
    start_from: 断点续跑时从第几条开始（0-based）
    """
    system_prompt, user_template = PROMPTS[PROMPT_STRATEGY]
    error_log_path = os.path.join(OUTPUT_DIR, f"error_log_{run_tag}.csv")
    temp_path      = os.path.join(OUTPUT_DIR, f"temp_{run_tag}.json")

    results = []
    total   = len(samples)

    # 断点续跑：加载已有临时文件
    if start_from > 0 and os.path.exists(temp_path):
        with open(temp_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        print(f"断点续跑：已加载 {len(results)} 条历史结果，从第 {start_from+1} 条继续。")

    try:
        for idx in range(start_from, total):
            sample    = samples[idx]
            query     = sample.get("narrative query", "")
            gt_titles = sample.get("merged_result", [])   # ground truth 列表

            print(f"\n--- [{idx+1}/{total}] ---")
            print(f"  Query: {query[:80].replace(chr(10),' ')}...")

            result_entry = {
                "sample_idx":   idx,
                "query":        query,
                "ground_truth": gt_titles,
                "n_gt":         len(gt_titles),
                "strategy":     PROMPT_STRATEGY,
                "model":        MODEL_NAME,
                "raw_output":   "",
                "parse_status": "failed",
                "n_recommended": 0,
                "recommendations": [],
                "metrics":      {},
                "extra":        {},          # CoT 版的 intent_summary / key_signals 等
                "token_usage":  {},
            }

            # 9-a. 调用 LLM
            user_content = user_template.replace("{query}", query)
            raw_output, usage = call_llm(system_prompt, user_content, idx)

            if raw_output is None:
                log_error(error_log_path, idx, query, "llm_call", "API 调用失败")
                results.append(result_entry)
                _save_temp(results, temp_path)
                time.sleep(RATE_LIMIT_DELAY)
                continue

            result_entry["raw_output"] = raw_output
            if usage:
                result_entry["token_usage"] = {
                    "prompt_tokens":     getattr(usage, 'prompt_tokens', 0),
                    "completion_tokens": getattr(usage, 'completion_tokens', 0),
                    "total_tokens":      getattr(usage, 'total_tokens', 0),
                }

            # 9-b. 解析输出
            parse_result = parse_recommendations(raw_output)
            recs, parse_status, extra = parse_result
            result_entry["parse_status"] = parse_status
            result_entry["extra"]        = extra
            result_entry["n_recommended"] = len(recs)

            if parse_status == "failed":
                print(f"  ⚠ 解析失败。原始输出前100字: {raw_output[:100]}")
                log_error(error_log_path, idx, query, "parse",
                          f"parse_failed | raw[:200]={raw_output[:200]}")

            # 9-c. 候选池对齐 + 命中标记
            gt_lower = {t.lower() for t in gt_titles}
            aligned_titles = []
            for rec in recs:
                aligned = align_title(rec["title"], pool_dict, pool_list)
                rec["aligned_title"] = aligned or ""
                rec["in_pool"]       = aligned is not None
                rec["is_hit"]        = (aligned is not None and
                                        aligned.lower() in gt_lower)
                if aligned:
                    aligned_titles.append(aligned)
                else:
                    aligned_titles.append("")   # 未命中池，不计分

            result_entry["recommendations"] = recs

            # 9-d. 指标计算
            if recs:
                result_entry["metrics"] = compute_metrics(
                    [r["aligned_title"] for r in recs],
                    gt_titles, EVAL_K
                )
                m = result_entry["metrics"]
                print(f"  解析={parse_status} | 推荐={len(recs)} | "
                      f"P@10={m.get('precision@10',0):.3f}  "
                      f"R@10={m.get('recall@10',0):.3f}  "
                      f"NDCG@10={m.get('ndcg@10',0):.3f}")

            results.append(result_entry)

            # 9-e. 定期保存临时文件
            if (idx + 1) % SAVE_EVERY == 0 or idx == total - 1:
                _save_temp(results, temp_path)
                print(f"  *** 临时进度已保存 ({len(results)}/{total}) ***")

            time.sleep(RATE_LIMIT_DELAY)

    except (KeyboardInterrupt, FatalAPIError) as e:
        print(f"\n处理中断: {e}")
        logging.critical(f"处理中断: {e}")
        save_results(results, run_tag, "interrupted")
        save_metrics_summary(results, run_tag)
        raise

    return results


def _save_temp(results: list, path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


# ──────────────────────────────────────────────
# 10. 用户交互入口
# ──────────────────────────────────────────────
def main():
    # 日志
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    logging.basicConfig(
        filename=os.path.join(OUTPUT_DIR, 'pipeline.log'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        encoding='utf-8'
    )

    print("=" * 60)
    print("  叙事驱动电影推荐系统")
    print(f"  模型     : {MODEL_NAME}")
    print(f"  策略     : {PROMPT_STRATEGY}")
    print(f"  输入     : {INPUT_JSON}")
    print(f"  候选池   : {CANDIDATE_CSV}")
    print(f"  输出目录 : {OUTPUT_DIR}")
    print("=" * 60)

    # 加载数据
    print("\n正在加载数据...")
    with open(INPUT_JSON, 'r', encoding='utf-8') as f:
        samples = json.load(f)
    print(f"  测试样本: {len(samples)} 条")

    pool_dict, pool_list = load_candidate_pool(CANDIDATE_CSV)
    print(f"  候选池  : {len(pool_list)} 部电影")

    # 选择处理范围
    print(f"\n共 {len(samples)} 条样本。")
    range_str = input("请输入要处理的样本编号范围（如 1-50，或直接回车处理全部）: ").strip()
    if range_str:
        try:
            parts = range_str.split('-')
            s_start = max(0, int(parts[0]) - 1)
            s_end   = min(len(samples), int(parts[1])) if len(parts) > 1 else len(samples)
            samples = samples[s_start:s_end]
            print(f"将处理第 {s_start+1} 到 {s_start+len(samples)} 条样本，共 {len(samples)} 条。")
        except (ValueError, IndexError):
            print("范围格式无效，将处理全部样本。")

    # 断点续跑
    run_tag   = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{PROMPT_STRATEGY}"
    start_idx = 0
    temp_path = os.path.join(OUTPUT_DIR, f"temp_{run_tag}.json")

    # 检查是否有同策略的未完成任务
    import glob
    existing_temps = sorted(glob.glob(os.path.join(OUTPUT_DIR, f"temp_*_{PROMPT_STRATEGY}.json")))
    if existing_temps:
        latest = existing_temps[-1]
        with open(latest, 'r', encoding='utf-8') as f:
            existing = json.load(f)
        print(f"\n检测到未完成任务: {latest}（已完成 {len(existing)} 条）")
        choice = input("是否从断点续跑？(y/n，默认 y): ").strip().lower()
        if choice != 'n':
            run_tag   = os.path.basename(latest).replace("temp_","").replace(".json","")
            start_idx = len(existing)
            temp_path = latest
            print(f"从第 {start_idx+1} 条继续。")

    # 主处理
    results = process_all(samples, pool_dict, pool_list, run_tag, start_from=start_idx)

    # 保存最终结果
    save_results(results, run_tag, "complete")
    save_metrics_summary(results, run_tag)

    # 清理临时文件
    if os.path.exists(temp_path):
        os.remove(temp_path)

    print("\n所有样本处理完成。")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被用户中断，进度已保存。")
    except FatalAPIError as e:
        print(f"\n致命 API 错误，程序终止: {e}")
    except Exception as e:
        print(f"\n未处理的错误: {e}")
        logging.critical(f"未处理的错误: {e}", exc_info=True)
