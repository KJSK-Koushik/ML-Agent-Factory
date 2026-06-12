"""Live smoke test for the OpenRouter LLM layer and the chatbot decision path.

Usage (from backend/):  .venv\\Scripts\\python -m scripts.llm_smoke [run_id]
Requires ML_FACTORY_OPENROUTER_API_KEY in the repo-root .env.
"""
from __future__ import annotations

import asyncio
import sys

from ml_factory.llm import get_chat_llm


async def smoke_llm() -> None:
    llm = get_chat_llm()
    if llm is None:
        print("FAIL: no OpenRouter API key configured")
        sys.exit(1)
    print(f"model chain: {llm.models}")
    chunks: list[str] = []
    async for chunk in llm.stream_chat(
        [{"role": "user", "content": "In one short sentence, what is overfitting?"}],
        system="You are a concise ML assistant.",
        max_tokens=60,
    ):
        chunks.append(chunk)
    print(f"LLM stream OK ({len(chunks)} chunks): {''.join(chunks).strip()}")


async def smoke_chatbot(run_id: str) -> None:
    from ml_factory.agents.chatbot import ArtifactChatbot

    chatbot = ArtifactChatbot()
    print(f"\n--- chatbot decision path for run {run_id} ---")
    chunks: list[str] = []
    async for chunk in chatbot.answer(run_id, "Location: Whitefield, Size: 3 BHK, Sqft: 1500 - what is the estimated price?"):
        chunks.append(chunk)
    print("".join(chunks).strip())
    print("\n--- chatbot general question path ---")
    chunks = []
    async for chunk in chatbot.answer(run_id, "Explain in plain words how trustworthy this model is for a buyer."):
        chunks.append(chunk)
    print("".join(chunks).strip())


def main() -> None:
    asyncio.run(smoke_llm())
    if len(sys.argv) > 1:
        asyncio.run(smoke_chatbot(sys.argv[1]))


if __name__ == "__main__":
    main()
