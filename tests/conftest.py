"""Keeps tests from calling, and paying for, a real language model when .env holds a key."""

import os

os.environ["GEMINI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
