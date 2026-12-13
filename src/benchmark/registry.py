from collections.abc import Callable
from functools import partial

import torch

from src.benchmark.config import BenchmarkConfig
from src.benchmark.models.base import BenchmarkModel
from src.benchmark.models.cohere import load_model as load_cohere
from src.benchmark.models.cohere_v2 import load_model as load_cohere_v2
from src.benchmark.models.lambda_audio import load_model as load_lambda_audio
from src.benchmark.models.lambda_audio_mlx import load_model as load_lambda_audio_mlx
from src.benchmark.models.parakeet import load_model as load_parakeet
from src.benchmark.models.reazonspeech import load_model as load_reazonspeech
from src.benchmark.models.whisper import load_model as load_whisper

MODEL_LOADERS: dict[str, Callable[[BenchmarkConfig, torch.device, str], BenchmarkModel]] = {
    "lambda-audio": load_lambda_audio,
    "lambda-audio-mlx": load_lambda_audio_mlx,
    "whisper": load_whisper,
    "kotoba-whisper": partial(load_whisper, model_id="kotoba-tech/kotoba-whisper-v2.2"),
    "reazonspeech": load_reazonspeech,
    "parakeet": load_parakeet,
    "cohere-transcribe": load_cohere,
    "cohere-transcribe-2": partial(load_cohere_v2, model_id="CohereLabs/cohere-transcribe-2.0"),
    "cohere-transcribe-2-nano": partial(load_cohere_v2, model_id="CohereLabs/cohere-transcribe-2.0-nano"),
}
