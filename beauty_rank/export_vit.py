"""Export a fixed-batch, INT8 ViT scoring model offline; no torch needed in production."""
import hashlib
from pathlib import Path
import sys

import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
from safetensors.torch import load_file
from transformers import ViTConfig, ViTForImageClassification


def export(weights, target):
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    if digest != "1f3a80f5c706bca73ca214109bf83b272fca7f90ee9a6d205be513a9376317d1":
        raise ValueError("wrong checkpoint")
    torch.set_num_threads(4)
    config = ViTConfig(num_labels=2, layer_norm_eps=1e-12)
    config._attn_implementation = "eager"
    model = ViTForImageClassification(config)
    model.load_state_dict(load_file(str(weights)))
    model.eval()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        fp = str(Path(tmp) / "fp.onnx")
        torch.onnx.export(model, torch.zeros(1, 3, 224, 224), fp, opset_version=17,
                          dynamo=False, input_names=["image"], output_names=["logits"])
        quantize_dynamic(fp, str(target), op_types_to_quantize=["MatMul"],
                         per_channel=True, weight_type=QuantType.QInt8,
                         extra_options={"MatMulConstBOnly": True})


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
