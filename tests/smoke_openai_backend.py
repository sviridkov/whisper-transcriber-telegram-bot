#!/usr/bin/env python3
"""Standalone smoke test for src/utils/openai_backend.py.

Usage:
    OPENAI_API_KEY=sk-... python tests/smoke_openai_backend.py <audio_path> [language]

Calls the OpenAI Whisper API directly via our backend module and writes a
.txt next to the input file. Skips Telegram entirely so it can run without
the full bot dependency tree (torch / GPUtil / openai-whisper).
"""

import asyncio
import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from utils.openai_backend import transcribe_audio_openai  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


async def main() -> int:
    if len(sys.argv) < 2:
        print("usage: smoke_openai_backend.py <audio_path> [language=ru]", file=sys.stderr)
        return 2

    audio_path = sys.argv[1]
    language = sys.argv[2] if len(sys.argv) >= 3 else "ru"

    if not os.path.isfile(audio_path):
        print(f"file not found: {audio_path}", file=sys.stderr)
        return 2

    output_dir = str(Path(audio_path).resolve().parent)
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-transcribe")

    print(f"\n→ Backend: OpenAI API")
    print(f"→ Model:   {model}")
    print(f"→ Lang:    {language}")
    print(f"→ Input:   {audio_path}")
    print(f"→ Output:  {output_dir}/\n")

    created_files, raw_content = await transcribe_audio_openai(
        audio_path=audio_path,
        output_dir=output_dir,
        model=model,
        language=language,
    )

    if not created_files:
        print("FAIL — no transcript produced", file=sys.stderr)
        return 1

    txt_path = created_files.get("txt")
    print(f"\nOK — wrote {txt_path}")
    print(f"chars: {len(raw_content)}")
    print(f"\n--- transcript preview ---")
    print(raw_content[:1000])
    print(f"--- end preview ---\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
