"""lzai-tts nano: tiny English TTS distilled from local Libra-TTS.

Pipeline: phonemes -> AR transformer over Qwen3-TTS-12Hz codec frames (trained here)
+ frozen Qwen3-TTS codec decoder (infrastructure). See ../PLAN.md.
"""

__version__ = "0.1.0"
