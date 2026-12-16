"""Loads config/voice.yaml and the Deepgram key. Everything else comes from app.config."""

import os
from functools import lru_cache

import yaml
from dotenv import dotenv_values

from app.config import ROOT


@lru_cache(maxsize=1)
def load_voice() -> dict:
    return yaml.safe_load((ROOT / 'config/voice.yaml').read_text(encoding='utf-8'))


def deepgram_key() -> str:
    key = os.environ.get('DEEPGRAM_API_KEY') or dotenv_values(ROOT / '.env').get('DEEPGRAM_API_KEY')
    if not key:
        raise RuntimeError('DEEPGRAM_API_KEY is missing from .env')
    return key
