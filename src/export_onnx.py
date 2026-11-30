"""Export the trained checkpoint, quantize to INT8, and benchmark CPU inference."""

import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding

from src.config import settings


def _file_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024.0 * 1024.0)


def _pytorch_weights_size_mb(model_dir: Path) -> float:
    weight_files = list(model_dir.glob("*.safetensors"))
    if not weight_files:
        weight_files = list(model_dir.glob("pytorch_model*.bin"))
    if not weight_files:
        raise FileNotFoundError(f"No PyTorch weight files found in {model_dir}.")
    return sum(path.stat().st_size for path in weight_files) / (1024.0 * 1024.0)


def export_and_benchmark(iterations: int = 100) -> None:
    """Export FP32 ONNX, produce dynamic INT8 ONNX, and print CPU benchmark."""
    if iterations < 1:
        raise ValueError("iterations must be at least one")
    if not settings.model_dir.is_dir():
        raise FileNotFoundError(
            f"Trained model not found at {settings.model_dir}. Run `python -m src.train` first."
        )
    settings.onnx_dir.mkdir(parents=True, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        settings.model_dir,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(settings.model_dir, local_files_only=True)
    tokenizer.save_pretrained(settings.onnx_dir)
    model.eval()

    prompt = "Please summarize the main points in this document."

    def tokenize_prompt() -> BatchEncoding:
        return tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=settings.max_length,
            padding="max_length",
        )

    def to_onnx_inputs(encoded: BatchEncoding) -> dict[str, np.ndarray]:
        return {
            name: np.asarray(encoded[name].numpy(), dtype=np.int64)
            for name in ("input_ids", "attention_mask")
        }

    sample = tokenize_prompt()
    fp32_path = settings.onnx_dir / "model.onnx"
    torch.onnx.export(
        model,
        (sample["input_ids"], sample["attention_mask"]),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids": {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    int8_path = settings.onnx_dir / "model_int8.onnx"
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
    )

    device = torch.device("cpu")
    model.to(device).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = settings.onnx_intra_op_threads
    session = ort.InferenceSession(
        str(int8_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    with torch.inference_mode():
        for _ in range(10):
            model(**tokenize_prompt())
    for _ in range(10):
        session.run(None, to_onnx_inputs(tokenize_prompt()))

    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(iterations):
            model(**tokenize_prompt())
    torch_latency = (time.perf_counter() - start) * 1000.0 / iterations

    start = time.perf_counter()
    for _ in range(iterations):
        session.run(None, to_onnx_inputs(tokenize_prompt()))
    onnx_latency = (time.perf_counter() - start) * 1000.0 / iterations

    print(f"{'Backend':<22} {'Precision':<14} {'Size (MB)':>12} {'Latency (ms)':>15}")
    print("-" * 67)
    print(
        f"{'PyTorch':<22} {'FP32':<14} "
        f"{_pytorch_weights_size_mb(settings.model_dir):>12.2f} "
        f"{torch_latency:>15.3f}"
    )
    print(
        f"{'ONNX Runtime':<22} {'Dynamic INT8':<14} "
        f"{_file_size_mb(int8_path):>12.2f} {onnx_latency:>15.3f}"
    )
    print(f"\nONNX artifacts and tokenizer saved to {settings.onnx_dir}")


if __name__ == "__main__":
    export_and_benchmark()
