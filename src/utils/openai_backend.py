#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# openai_backend.py
#
# OpenAI Whisper API backend for the transcriber bot.
# Mirrors the return shape of transcription_handler.transcribe_audio()
# so the rest of the bot does not need to change.

import asyncio
import logging
import os

from openai import AsyncOpenAI

from utils.reencode_to_target_size import reencode_mp3_strict

logger = logging.getLogger(__name__)

OPENAI_MAX_UPLOAD_BYTES = 25 * 1024 * 1024
DEFAULT_TARGET_MB = 24.0


async def transcribe_audio_openai(
    audio_path: str,
    output_dir: str,
    model: str,
    language: str,
    api_key: str | None = None,
    prompt: str | None = None,
) -> tuple[dict, str]:
    """Transcribe via OpenAI Whisper API.

    Returns (created_files, raw_content) — same shape as the local backend.
    Only 'txt' is populated; gpt-4o-transcribe / gpt-4o-mini-transcribe do not
    return SRT/VTT. whisper-1 also returns only the configured response_format.
    """
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        logger.error("OPENAI_API_KEY not set; OpenAI backend cannot run.")
        return {}, ""

    upload_path = await _ensure_under_limit(audio_path)
    if upload_path is None:
        return {}, ""

    client = AsyncOpenAI(api_key=api_key)
    kwargs: dict = {"model": model, "response_format": "text"}
    if language and language != "auto":
        kwargs["language"] = language
    if prompt:
        kwargs["prompt"] = prompt

    logger.info(
        f"OpenAI API call: model={model} language={language or 'auto'} "
        f"file={upload_path} size={os.path.getsize(upload_path)}b"
    )
    try:
        with open(upload_path, "rb") as fp:
            response = await client.audio.transcriptions.create(file=fp, **kwargs)
    except Exception as e:
        logger.error(f"OpenAI transcription failed: {e}")
        return {}, ""

    raw_content = response if isinstance(response, str) else getattr(response, "text", str(response))
    raw_content = (raw_content or "").strip()

    if not raw_content:
        logger.warning("OpenAI returned empty transcript.")
        return {}, ""

    base_filename = os.path.splitext(os.path.basename(audio_path))[0]
    os.makedirs(output_dir, exist_ok=True)
    txt_path = os.path.join(output_dir, f"{base_filename}.txt")
    with open(txt_path, "w", encoding="utf-8") as fp:
        fp.write(raw_content + "\n")

    logger.info(f"OpenAI transcription written: {txt_path} ({len(raw_content)} chars)")
    return {"txt": txt_path}, raw_content


async def _ensure_under_limit(audio_path: str) -> str | None:
    """Return a path <= 25 MB. Re-encodes to MP3 if needed."""
    try:
        size = os.path.getsize(audio_path)
    except OSError as e:
        logger.error(f"Could not stat audio file: {e}")
        return None

    if size <= OPENAI_MAX_UPLOAD_BYTES:
        return audio_path

    logger.info(
        f"File {audio_path} is {size} bytes (> {OPENAI_MAX_UPLOAD_BYTES}). "
        f"Re-encoding to fit OpenAI 25 MB limit."
    )
    # reencode_mp3_strict is synchronous (subprocess + ffmpeg loop).
    # Off-load to a thread so the bot's event loop keeps serving other users.
    reencoded = await asyncio.to_thread(
        reencode_mp3_strict, audio_path, DEFAULT_TARGET_MB, 12
    )
    if reencoded is None or not os.path.exists(reencoded):
        logger.error(f"Re-encoding failed for {audio_path}")
        return None

    if os.path.getsize(reencoded) > OPENAI_MAX_UPLOAD_BYTES:
        logger.error(f"Re-encoded file still > 25 MB: {reencoded}")
        return None

    return reencoded
