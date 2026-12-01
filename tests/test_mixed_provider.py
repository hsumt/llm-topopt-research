"""No-network tests for mixed model transport routing and response normalization."""
from __future__ import annotations

import os
import subprocess
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from project.agents import client as ai
from project.agents.errors import ModelCallError
from pydantic import BaseModel


class Answer(BaseModel):
    text: str


class MockOpenAIClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.seen = []

    def create(self, **kwargs):
        self.seen.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"text":"ok"}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


class MockAnthropicClient:
    def __init__(self):
        self.messages = SimpleNamespace(create=self.create)
        self.seen = []

    def create(self, **kwargs):
        self.seen.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"text":"ok"}')],
            stop_reason="end_turn",
            usage=SimpleNamespace(input_tokens=11, output_tokens=6),
        )


class RoutingTests(unittest.TestCase):
    def test_foundry_base_url(self):
        expected = "https://example.services.ai.azure.com/anthropic"
        for inp in (expected, expected + "/", expected + "/v1", expected + "/v1/messages"):
            self.assertEqual(ai._foundry_claude_base_url(inp), expected)
        for inp in ("http://example/anthropic", "https://example/openai/v1", "https://example/anthropic?bad=1"):
            with self.assertRaises(ModelCallError):
                ai._foundry_claude_base_url(inp)

    def test_gpt_uses_openai_completions(self):
        fake = MockOpenAIClient()
        with patch.object(ai, "PROVIDER", "azure"), patch.object(ai, "MODEL", "gpt-6-astra"), patch.object(ai, "_client", return_value=fake), patch.object(ai, "_write_cache"), patch.object(ai.trace, "record_call"):
            result, usage = ai._call_model(step="parse", prompt="p", payload={"x": 1}, output_type=Answer, max_tokens=32, bypass_cache=True)
        self.assertEqual(result.text, "ok")
        self.assertEqual(usage.input_tokens, 10)
        self.assertEqual(len(fake.seen), 1)

    def test_foundry_claude_uses_anthropic_messages(self):
        fake = MockAnthropicClient()
        with patch.object(ai, "PROVIDER", "azure"), patch.object(ai, "MODEL", "claude-opus-5-5"), patch.dict(os.environ, {"FORMULATION_CLAUDE_TRANSPORT": "foundry"}), patch.object(ai, "_client", return_value=fake), patch.object(ai, "_write_cache"), patch.object(ai.trace, "record_call"):
            result, usage = ai._call_model(step="parse", prompt="p", payload={"x": 1}, output_type=Answer, max_tokens=32, bypass_cache=True)
        self.assertEqual(result.text, "ok")
        self.assertEqual(usage.output_tokens, 6)
        self.assertEqual(len(fake.seen), 1)

    def test_direct_anthropic_is_explicit(self):
        with patch.object(ai, "PROVIDER", "azure"), patch.object(ai, "MODEL", "claude-opus-5-5"), patch.dict(os.environ, {"FORMULATION_CLAUDE_TRANSPORT": "anthropic"}):
            self.assertEqual(ai._transport(), "anthropic")

    def test_foundry_does_not_use_direct_anthropic_secret(self):
        env = {"FORMULATION_CLAUDE_TRANSPORT": "foundry", "ANTHROPIC_API_KEY": "pretend-direct-key", "AZURE_CLAUDE_ENDPOINT": "https://example.services.ai.azure.com/anthropic"}
        with patch.object(ai, "PROVIDER", "azure"), patch.object(ai, "MODEL", "claude-opus-5-5"), patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ModelCallError) as cm:
                ai._client()
        self.assertEqual(cm.exception.code, "missing_claude_foundry_config")

    def test_fresh_subprocess_models_route_separately(self):
        code = 'from project.agents import client as ai; print(ai.MODEL + "::" + ai._transport())'
        for model, expected in (("gpt-6-astra", "azure_openai"), ("claude-opus-5-5", "azure_claude")):
            env = os.environ.copy()
            env.update({"FORMULATION_PROVIDER": "azure", "FORMULATION_MODEL": model, "FORMULATION_CLAUDE_TRANSPORT": "foundry"})
            result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.strip(), model + "::" + expected)


if __name__ == "__main__":
    unittest.main()
