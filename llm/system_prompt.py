"""Re-export TIA system prompt builder at `llm.system_prompt`."""

from llm.prompts.system_prompt import BASE_TIA_SYSTEM_PROMPT, build_system_prompt

__all__ = ["BASE_TIA_SYSTEM_PROMPT", "build_system_prompt"]
