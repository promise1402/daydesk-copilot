import importlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llama_cpp

import daydesk.llm as llm
from daydesk.config import PROJECT_ROOT


class LoadLlmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.models_directory = llm.MODELS_DIRECTORY
        self.temp_directory = tempfile.TemporaryDirectory(
            dir=self.models_directory
        )
        self.model_path = Path(self.temp_directory.name) / "test-model.gguf"
        self.model_path.touch()

    def tearDown(self) -> None:
        self.temp_directory.cleanup()

    def test_loads_configured_relative_model_with_cpu_settings(self) -> None:
        relative_path = self.model_path.relative_to(PROJECT_ROOT)
        expected_model = self.model_path.resolve()
        model = object()

        with (
            patch.object(llm, "LLM_MODEL_PATH", str(relative_path)),
            patch.object(llm, "Llama", return_value=model) as llama_loader,
        ):
            loaded_model = llm.load_llm()

        self.assertIs(loaded_model, model)
        llama_loader.assert_called_once_with(
            model_path=str(expected_model),
            n_ctx=4096,
            n_threads=2,
            n_threads_batch=2,
            n_gpu_layers=0,
            offload_kqv=False,
            verbose=False,
        )

    def test_relative_path_resolves_from_project_root_not_working_directory(self) -> None:
        relative_path = self.model_path.relative_to(PROJECT_ROOT)
        expected_model = self.model_path.resolve()
        original_directory = Path.cwd()

        with tempfile.TemporaryDirectory() as working_directory:
            try:
                os.chdir(working_directory)
                with (
                    patch.object(llm, "LLM_MODEL_PATH", str(relative_path)),
                    patch.object(llm, "Llama") as llama_loader,
                ):
                    llm.load_llm()
            finally:
                os.chdir(original_directory)

        self.assertEqual(
            llama_loader.call_args.kwargs["model_path"],
            str(expected_model),
        )

    def test_accepts_absolute_model_path_inside_models_directory(self) -> None:
        expected_model = self.model_path.resolve()

        with (
            patch.object(llm, "LLM_MODEL_PATH", str(self.model_path)),
            patch.object(llm, "Llama") as llama_loader,
        ):
            llm.load_llm()

        llama_loader.assert_called_once()
        self.assertEqual(
            llama_loader.call_args.kwargs["model_path"],
            str(expected_model),
        )

    def test_missing_model_file_raises_clear_error_before_loading(self) -> None:
        missing_path = self.model_path.with_name("missing-model.gguf")

        with (
            patch.object(llm, "LLM_MODEL_PATH", str(missing_path)),
            patch.object(llm, "Llama") as llama_loader,
            self.assertRaisesRegex(FileNotFoundError, str(missing_path)),
        ):
            llm.load_llm()

        llama_loader.assert_not_called()

    def test_rejects_path_outside_models_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outside_model = Path(directory) / "outside.gguf"
            outside_model.touch()

            with (
                patch.object(llm, "LLM_MODEL_PATH", str(outside_model)),
                patch.object(llm, "Llama") as llama_loader,
                self.assertRaisesRegex(ValueError, "outside the project's"),
            ):
                llm.load_llm()

        llama_loader.assert_not_called()

    def test_rejects_symlink_resolving_outside_models_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            outside_model = Path(directory) / "outside.gguf"
            outside_model.touch()
            symlink = Path(self.temp_directory.name) / "outside-link.gguf"
            try:
                symlink.symlink_to(outside_model)
            except (NotImplementedError, OSError) as error:
                self.skipTest(f"Symlinks are unavailable: {error}")

            try:
                with (
                    patch.object(llm, "LLM_MODEL_PATH", str(symlink)),
                    patch.object(llm, "Llama") as llama_loader,
                    self.assertRaisesRegex(ValueError, "outside the project's"),
                ):
                    llm.load_llm()
            finally:
                symlink.unlink(missing_ok=True)

        llama_loader.assert_not_called()

    def test_initialization_error_has_context_and_preserves_cause(self) -> None:
        original_error = RuntimeError("runtime initialization failed")
        expected_model = self.model_path.resolve()

        with (
            patch.object(llm, "LLM_MODEL_PATH", str(self.model_path)),
            patch.object(llm, "Llama", side_effect=original_error),
            self.assertRaisesRegex(RuntimeError, str(expected_model)) as caught,
        ):
            llm.load_llm()

        self.assertIs(caught.exception.__cause__, original_error)
        self.assertIn(str(original_error), str(caught.exception))

    def test_import_does_not_construct_llama(self) -> None:
        with patch.object(llama_cpp, "Llama") as llama_constructor:
            importlib.reload(llm)
            llama_constructor.assert_not_called()

        importlib.reload(llm)


if __name__ == "__main__":
    unittest.main()
