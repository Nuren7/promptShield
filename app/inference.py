"""Local ONNX Runtime inference engine."""

from pathlib import Path
from typing import Protocol

from src.config import settings


class InferenceEngine(Protocol):
    """Minimal interface required by the API."""

    @property
    def backend(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def predict(self, prompt: str) -> tuple[float, float]: ...

    def close(self) -> None: ...


class OnnxInferenceEngine:
    """Tokenize input locally and score it with a quantized ONNX model."""

    def __init__(
        self,
        model_dir: Path | None = None,
        max_length: int | None = None,
    ) -> None:
        self.model_dir = model_dir or settings.onnx_dir
        self.max_length = max_length or settings.max_length
        model_path = self.model_dir / "model_int8.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Quantized ONNX model not found at {model_path}. "
                "Run `python -m src.export_onnx` first."
            )

        import onnxruntime as ort
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.onnx_intra_op_threads
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self.session.get_inputs()}

    @property
    def backend(self) -> str:
        return "onnxruntime-int8-cpu"

    @property
    def model_name(self) -> str:
        return settings.model_name

    def predict(self, prompt: str) -> tuple[float, float]:
        """Return injection probability and elapsed inference time in ms."""
        import time

        import numpy as np

        start = time.perf_counter()
        encoded = self.tokenizer(
            prompt,
            return_tensors="np",
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
        )
        inputs = {
            name: np.asarray(encoded[name], dtype=np.int64)
            for name in ("input_ids", "attention_mask")
            if name in self._input_names and name in encoded
        }
        missing = self._input_names.difference(inputs)
        if missing:
            raise RuntimeError(f"Tokenizer did not produce ONNX inputs: {sorted(missing)}")

        outputs = self.session.run(None, inputs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logits = np.asarray(outputs[0], dtype=np.float64)
        shifted = logits[0] - np.max(logits[0])
        probabilities = np.exp(shifted) / np.exp(shifted).sum()
        return float(probabilities[1]), elapsed_ms

    def close(self) -> None:
        """Release the session reference."""
        self.session = None
