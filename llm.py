"""LLM factory. fast=True gives a smaller, quicker model for simple steps."""
import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

MAIN_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
FAST_MODEL = os.getenv("FAST_LLM_MODEL", "openai/gpt-oss-20b")


def get_llm(temperature: float = 0.0, fast: bool = False) -> ChatGroq:
    return ChatGroq(
        model=FAST_MODEL if fast else MAIN_MODEL,
        temperature=temperature,
        max_retries=3,
        timeout=60,
    )