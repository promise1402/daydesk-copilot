from pathlib import Path

from llama_cpp import Llama

from daydesk.config import LLM_MODEL_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIRECTORY = PROJECT_ROOT / "data" / "models"


def load_llm() -> Llama:
    """Load the configured local GGUF model for CPU inference."""
    configured_path = Path(LLM_MODEL_PATH)
    if not configured_path.is_absolute():
        configured_path = PROJECT_ROOT / configured_path
    model_path = configured_path.resolve()

    if not model_path.is_relative_to(MODELS_DIRECTORY):
        raise ValueError(
            f"LLM model path '{model_path}' is outside the project's "
            f"data/models directory '{MODELS_DIRECTORY}'"
        )

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Local LLM model file not found at '{model_path}'. "
            "Check LLM_MODEL_PATH and place the GGUF file under data/models/."
        )

    try:
        return Llama(
            model_path=str(model_path),
            n_ctx=4096,
            n_threads=2,
            n_threads_batch=2,
            n_gpu_layers=0,
            offload_kqv=False,
            verbose=False,
        )
    except (OSError, RuntimeError, ValueError) as error:
        raise RuntimeError(
            f"Could not load local LLM model from '{model_path}': {error}"
        ) from error
