"""Demonstrate Gemini failing and Groq taking over, or test a real Gemini call.

Usage:
    python scripts/demo_fallback.py               # Offline deterministic demo
    python scripts/demo_fallback.py --live        # Forces Gemini failure, calls real Groq using .env
    python scripts/demo_fallback.py --test-gemini # Calls real Gemini using .env
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from orchestrator.llm import (
    FallbackLLMClient,
    GeminiProvider,
    GroqProvider,
    LLMProvider,
    LLMResponse,
    LLMTransientError,
    Message,
    MockProvider,
    RetryConfig,
    TokenLogger,
    TokenUsage,
    load_env_file,
)
from orchestrator.llm.gemini import DEFAULT_GEMINI_MODEL
from orchestrator.llm.groq import DEFAULT_GROQ_MODEL


def build_demo_providers(live: bool) -> list[LLMProvider]:
    failing_gemini = MockProvider(
        responses=[
            LLMTransientError(
                "Simulated Gemini 503 Service Unavailable",
                provider="gemini",
                status_code=503,
            ),
            LLMTransientError(
                "Simulated Gemini 503 Service Unavailable",
                provider="gemini",
                status_code=503,
            ),
        ],
        name="gemini",
        model=DEFAULT_GEMINI_MODEL,
    )

    if live:
        load_env_file(ROOT / ".env")
        groq: LLMProvider = GroqProvider()
    else:
        groq = MockProvider(
            responses=[
                LLMResponse(
                    content="Hello from Groq! Fallback succeeded after Gemini returned 503.",
                    model=DEFAULT_GROQ_MODEL,
                    provider="groq",
                    usage=TokenUsage(prompt_tokens=18, completion_tokens=12, total_tokens=30),
                    latency_ms=42.5,
                )
            ],
            name="groq",
            model=DEFAULT_GROQ_MODEL,
        )

    return [failing_gemini, groq]


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo Gemini -> Groq fallback or test Gemini.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--live",
        action="store_true",
        help="Force Gemini failure and use real Groq API key from .env for fallback.",
    )
    mode.add_argument(
        "--test-gemini",
        action="store_true",
        help="Send a real test prompt to Gemini using GEMINI_API_KEY from .env.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )

    token_logger = TokenLogger()
    messages = [
        Message(role="system", content="You are a concise assistant."),
        Message(role="user", content="Confirm which provider answered this prompt."),
    ]

    if args.test_gemini:
        load_env_file(ROOT / ".env")
        client = FallbackLLMClient(
            providers=[GeminiProvider()],
            retry_config=RetryConfig(max_retries=1, base_delay=0.5, max_delay=2.0, jitter=False),
            token_logger=token_logger,
        )
        heading = "Gemini Live Test Result"
    else:
        client = FallbackLLMClient(
            providers=build_demo_providers(live=args.live),
            retry_config=RetryConfig(max_retries=1, base_delay=0.1, max_delay=0.5, jitter=False),
            token_logger=token_logger,
        )
        heading = "Demo Result"

    response = client.generate(messages)

    print(f"\n--- {heading} ---")
    print(f"Answered by : {response.provider} ({response.model})")
    print(f"Content     : {response.content}")
    print(f"Token usage : {token_logger.summary()}")
    print(f"Fallback?   : {token_logger.entries[-1].fallback_used}")


if __name__ == "__main__":
    main()
