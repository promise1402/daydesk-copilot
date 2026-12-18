from llama_cpp import Llama

from daydesk.config import LLM_MODEL_PATH, resolve_project_path


MODELS_DIRECTORY = resolve_project_path("data/models")


def load_llm() -> Llama:
    """Load the configured local GGUF model for CPU inference."""
    model_path = resolve_project_path(LLM_MODEL_PATH)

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
