"""Smoke test: confirm the OpenRouter API key loads and a model responds.

Run with: uv run scripts/smoke_test.py
"""
import os

from dotenv import load_dotenv
from openai import OpenAI

# Load variables from the .env file in the repo root into the environment,
# so the API key never has to appear in source code.
load_dotenv()

# Retrieve the key the same way as Lecture 6 (os.getenv), then fail
# immediately with a clear message if it's missing.
api_key = os.getenv("OPENROUTER_API_KEY")
if api_key is None:
    raise RuntimeError("OPENROUTER_API_KEY not found. Is .env in the repo root?")

# OpenRouter follows the OpenAI Chat Completions format, so the standard
# OpenAI client works once it is pointed at OpenRouter's base URL.
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

# GPT-6 Luna: the cheapest GPT-6 tier, enough for a connectivity check.
MODEL = "openai/gpt-6-luna"

response = client.chat.completions.create(
    model=MODEL,
    # Ask for an exact phrase so success is unambiguous.
    messages=[{"role": "user", "content": "Reply with exactly: harness online"}],
    # Luna reasons by default ("medium"). Reasoning tokens are billed as
    # output tokens, and this task needs no thinking, so turn it off.
    reasoning_effort="none",
)

# choices is a list of alternative answers; we requested one, so take [0].
print(response.choices[0].message.content)

# Input and output tokens are priced differently, so print them separately.
print("prompt tokens:", response.usage.prompt_tokens)
print("completion tokens:", response.usage.completion_tokens)
print("total tokens:", response.usage.total_tokens)