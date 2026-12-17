"""Export the ICCV FPEM release for single-face CPU inference. See README.md."""
from pathlib import Path
from unittest.mock import patch
import argparse
import hashlib
from tempfile import TemporaryDirectory

import onnx

import clip
import torch
from torch import nn
from torch.nn.functional import interpolate, normalize
from nets.Clips import FPEM


def resize_matrix(size):
    # Bilinear antialiasing is separable. Bake the two fixed kernels for ORT.
    basis = torch.eye(224).reshape(1, 224, 1, 224)
    return interpolate(basis, size=(1, size), mode='bilinear',
                       align_corners=False, antialias=True)[0, :, 0].contiguous()


class SingleFace(nn.Module):
    def __init__(self, model):
        super().__init__()
        tower = model.FACLIP.clip
        self.visual = tower.visual
        self.swin = model.SwinGFVQA_ca
        self.fuse = model.fuse
        with torch.no_grad():
            self.register_buffer('text', normalize(tower.encode_text(model.texts), dim=1).T)
            self.register_buffer('scale', tower.logit_scale.exp())
            self.register_buffer('levels', torch.arange(1., 6.))
            self.register_buffer('r112', resize_matrix(112))
            self.register_buffer('r160', resize_matrix(160))

    def forward(self, image):
        small = self.r112.T @ (image @ self.r112)
        mid = self.r160.T @ (image @ self.r160)
        _, face, _ = self.swin((small, mid))
        feature = self.fuse(self.visual(image).unsqueeze(1), face.unsqueeze(1))
        logits = (self.scale * normalize(feature[:, 0], dim=1)) @ self.text
        return (logits.softmax(-1) * self.levels).sum(-1)


def empty_clip(*args, **kwargs):
    return clip.model.CLIP(512, 224, 12, 768, 16, 77, 49408, 512, 8, 12), None


def export_graph(checkpoint, output):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != '5e18fb2a807366bd1f4bf8498493437059c60d4862a2f5b54ab664cc92af9615':
        raise ValueError('unexpected FPEM weights')
    torch.set_num_threads(4)
    with patch.object(clip, 'load', empty_clip), patch.object(torch.cuda, 'current_device', lambda: 'cpu'):
        model = FPEM()
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
    model.load_state_dict({k.removeprefix('FPEM_add.'): v for k, v in weights.items()})
    model.eval()
    net = SingleFace(model).eval()
    del weights, model
    torch.backends.mha.set_fastpath_enabled(False)
    torch.onnx.export(net, torch.zeros(1, 3, 224, 224), str(output),
                      input_names=['image'], output_names=['score'],
                      opset_version=17, dynamo=False)


def export(checkpoint, output):
    # External tensors are mapped from disk by ORT. Always build in a fresh
    # directory so another export cannot append to, or overwrite, live weights.
    weights = output.with_suffix('.bin')
    if weights.exists() or output.exists():
        raise FileExistsError('use a new output location')
    with TemporaryDirectory() as tmp:
        graph = Path(tmp) / 'full.onnx'
        export_graph(checkpoint, graph)
        onnx.save_model(onnx.load(graph), str(output), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights.name,
                        size_threshold=65536)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('checkpoint', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    export(args.checkpoint, args.output)
