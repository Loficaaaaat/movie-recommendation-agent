from openai import OpenAI
from dotenv import load_dotenv
import os
import httpx

# Load .env from app/ directory
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_APP_DIR, ".env"))

# DeepSeek API (OpenAI-compatible) with retry and longer timeout
client = OpenAI(
    api_key=os.environ.get("API_KEY"),
    base_url=os.environ.get("API_BASE_URL", "https://api.deepseek.com"),
    timeout=httpx.Timeout(120.0, connect=30.0),
    max_retries=3,
)
model = os.environ.get("MODEL", "deepseek-chat")

# create a directory for saving the chat history
chat_history_path = os.path.join(_APP_DIR, "chat_history/")
if not os.path.exists(chat_history_path):
    os.makedirs(chat_history_path)
