#!/usr/bin/env python3
"""Export ESM2-650M (FP4-dequantized FP16, matching tea_convert) + TEA head (FP32) to a flat binary."""

import argparse
import hashlib
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, BitsAndBytesConfig

# Allow importing tea.model from sibling tea repo if not installed in site-packages
TEA_REPO = Path(__file__).resolve().parents[1] / "tea"
if TEA_REPO.is_dir() and str(TEA_REPO) not in sys.path:
    sys.path.insert(0, str(TEA_REPO))

from tea.model import Tea

ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"
ESM2_REVISION = "08e4846e537177426273712802403f7ba8261b6c"
TEA_MODEL = "PickyBinders/tea"
TEA_REVISION = "dev"

ALIGN = 256


def write_aligned(f, arr: np.ndarray) -> int:
    pos = f.tell()
    pad = (ALIGN - (pos % ALIGN)) % ALIGN
    if pad:
        f.write(b"\x00" * pad)
    offset = f.tell()
    data = np.ascontiguousarray(arr).tobytes()
    f.write(data)
    return offset


def export_weights(output_path: Path, *, use_fp4: bool = True, tea_path: str | None = None,
                   local_files_only: bool = False, calib_fasta: Path | None = None, calib_n: int = 64):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if use_fp4 and device.type != "cuda":
        raise RuntimeError("4-bit FP4 export requires a CUDA GPU (matching tea_convert)")

    print(f"Loading TEA head (source={tea_path or f'{TEA_MODEL}@{TEA_REVISION}'})...", flush=True)
    if tea_path:
        head = Tea.from_pretrained(tea_path).eval()
    else:
        head = Tea.from_pretrained(TEA_MODEL, revision=TEA_REVISION, local_files_only=local_files_only).eval()

    assert head.representation_size == 1280 and head.hidden_size == 1280 and head.codebook_size == 20, (
        f"Unexpected TEA head dimensions: {head.representation_size}, {head.hidden_size}, {head.codebook_size}"
    )

    print(f"Loading ESM2-650M ({ESM2_MODEL}@{ESM2_REVISION}, fp4={use_fp4})...", flush=True)
    if use_fp4:
        encoder = AutoModel.from_pretrained(
            ESM2_MODEL,
            revision=ESM2_REVISION,
            local_files_only=local_files_only,
            dtype=torch.float16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="fp4",
                bnb_4bit_use_double_quant=False,
                bnb_4bit_compute_dtype=torch.float16,
            ),
            device_map={"": str(device)},
            add_pooling_layer=False,
        ).eval()
        try:
            encoder = encoder.dequantize(dtype=torch.float16).eval()
        except TypeError:
            encoder = encoder.dequantize().to(dtype=torch.float16).eval()
    else:
        encoder = AutoModel.from_pretrained(
            ESM2_MODEL,
            revision=ESM2_REVISION,
            local_files_only=local_files_only,
            dtype=torch.float16,
            add_pooling_layer=False,
        ).eval()

    cfg = encoder.config
    vocab_size = cfg.vocab_size
    hidden_size = cfg.hidden_size
    num_layers = cfg.num_hidden_layers
    num_heads = cfg.num_attention_heads
    ffn_size = cfg.intermediate_size
    layer_norm_eps = float(cfg.layer_norm_eps)
    token_dropout_scale = float(1.0 - 0.15 * 0.8) if cfg.token_dropout else 1.0

    assert vocab_size == 33 and hidden_size == 1280 and num_layers == 33 and num_heads == 20 and ffn_size == 5120, (
        f"Unexpected ESM2 config: {vocab_size}, {hidden_size}, {num_layers}, {num_heads}, {ffn_size}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    def to_fp16(t: torch.Tensor) -> np.ndarray:
        return t.detach().to(device="cpu", dtype=torch.float16).contiguous().numpy()

    def to_fp32_via_fp16(t: torch.Tensor) -> np.ndarray:
        return t.detach().to(device="cpu", dtype=torch.float16).to(dtype=torch.float32).contiguous().numpy()

    def to_fp32(t: torch.Tensor) -> np.ndarray:
        return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()

    # Optional SmoothQuant activation channel absmax calibration (for --int8 / --fp8)
    calib_act = None
    if calib_fasta is not None:
        import gzip
        from itertools import islice
        from biotite.sequence.io.fasta import FastaFile
        from transformers import AutoTokenizer
        from tea.encoding import enable_fp32_rotary as _enable_fp32_rotary_v4

        print(f"Calibrating SmoothQuant channel scales on {calib_n} sequences from {calib_fasta}...", flush=True)
        if not hasattr(encoder, "rotary_embeddings"):
            _enable_fp32_rotary_v4(encoder)
        tok = AutoTokenizer.from_pretrained(
            ESM2_MODEL, revision=ESM2_REVISION, local_files_only=local_files_only,
            do_lower_case=False, use_fast=True,
        )
        opener = gzip.open if str(calib_fasta).endswith(".gz") else open
        seqs = []
        with opener(calib_fasta, "rt") as fh:
            for _, seq in islice(FastaFile.read_iter(fh), calib_n):
                seqs.append(seq.upper().translate(str.maketrans({c: "X" for c in "UZOBJ"})))

        act_max = {}
        hooks = []
        def reg(name, mod):
            def fn(_m, inp, _out):
                v = inp[0].detach().float().abs().amax(dim=(0, 1))
                act_max[name] = v if name not in act_max else torch.maximum(act_max[name], v)
            hooks.append(mod.register_forward_hook(fn))

        for l, layer in enumerate(encoder.encoder.layer):
            reg(f"L{l}.qkv", layer.attention.self.query)
            reg(f"L{l}.out", layer.attention.output.dense)
            reg(f"L{l}.fc1", layer.intermediate.dense)
            reg(f"L{l}.fc2", layer.output.dense)

        with torch.inference_mode():
            for i in range(0, len(seqs), 16):
                enc_in = tok(seqs[i:i+16], return_tensors="pt", padding=True, add_special_tokens=True)
                enc_in = {k: v.to(device) for k, v in enc_in.items()}
                encoder(**enc_in)
        for h in hooks:
            h.remove()
        calib_act = act_max
        print(f"Calibrated SmoothQuant across {len(seqs)} sequences ({sum(len(s) for s in seqs):,} residues).", flush=True)

    flags = (1 if use_fp4 else 0) | (2 if calib_act is not None else 0)
    version = 2 if calib_act is not None else 1
    header = struct.pack(
        "<8s8I2fI3I",
        b"CUTEA001",
        version,
        vocab_size,
        hidden_size,
        num_layers,
        num_heads,
        ffn_size,
        head.codebook_size,
        head.hidden_size,
        layer_norm_eps,
        token_dropout_scale,
        flags,
        0, 0, 0,
    )
    assert len(header) == 64

    with tmp_path.open("wb") as f:
        f.write(header)

        # 1. Word embeddings [vocab_size, hidden_size] FP16
        write_aligned(f, to_fp16(encoder.embeddings.word_embeddings.weight))

        # 2. Transformer layers 0..num_layers-1
        for l, layer in enumerate(encoder.encoder.layer):
            # Pre-attention LayerNorm (FP32 from FP16)
            write_aligned(f, to_fp32_via_fp16(layer.attention.LayerNorm.weight))
            write_aligned(f, to_fp32_via_fp16(layer.attention.LayerNorm.bias))

            # Fused QKV [3*C, C] FP16 and bias [3*C] FP16
            wq = layer.attention.self.query.weight
            wk = layer.attention.self.key.weight
            wv = layer.attention.self.value.weight
            bq = layer.attention.self.query.bias
            bk = layer.attention.self.key.bias
            bv = layer.attention.self.value.bias
            write_aligned(f, to_fp16(torch.cat([wq, wk, wv], dim=0)))
            write_aligned(f, to_fp16(torch.cat([bq, bk, bv], dim=0)))

            # Attention output projection [C, C] FP16 and bias [C] FP16
            write_aligned(f, to_fp16(layer.attention.output.dense.weight))
            write_aligned(f, to_fp16(layer.attention.output.dense.bias))

            # Pre-FFN LayerNorm (FP32 from FP16)
            write_aligned(f, to_fp32_via_fp16(layer.LayerNorm.weight))
            write_aligned(f, to_fp32_via_fp16(layer.LayerNorm.bias))

            # FFN FC1 [FFN, C] FP16 and bias [FFN] FP16
            write_aligned(f, to_fp16(layer.intermediate.dense.weight))
            write_aligned(f, to_fp16(layer.intermediate.dense.bias))

            # FFN FC2 [C, FFN] FP16 and bias [C] FP16
            write_aligned(f, to_fp16(layer.output.dense.weight))
            write_aligned(f, to_fp16(layer.output.dense.bias))

        # 3. Final LayerNorm (FP32 from FP16)
        write_aligned(f, to_fp32_via_fp16(encoder.encoder.emb_layer_norm_after.weight))
        write_aligned(f, to_fp32_via_fp16(encoder.encoder.emb_layer_norm_after.bias))

        # 4. TEA Head (FP32)
        write_aligned(f, to_fp32(head.dense.weight))
        write_aligned(f, to_fp32(head.dense.bias))
        write_aligned(f, to_fp32(head.layer_norm.weight))
        write_aligned(f, to_fp32(head.layer_norm.bias))
        write_aligned(f, to_fp32(head.decoder.weight))
        write_aligned(f, to_fp32(head.decoder.bias))

        # 5. Optional SmoothQuant calibration channel absmaxes (FP32, version 2)
        if calib_act is not None:
            for l in range(num_layers):
                write_aligned(f, to_fp32(calib_act[f"L{l}.qkv"]))
                write_aligned(f, to_fp32(calib_act[f"L{l}.out"]))
                write_aligned(f, to_fp32(calib_act[f"L{l}.fc1"]))
                write_aligned(f, to_fp32(calib_act[f"L{l}.fc2"]))

    os.replace(tmp_path, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    h = hashlib.sha256()
    with output_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    print(f"Exported {output_path} ({size_mb:.2f} MiB, sha256={h.hexdigest()[:16]}...)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", "-o", type=Path, default=Path("weights/cutea_esm2_650m_fp4.bin"))
    p.add_argument("--no-fp4", action="store_true", help="Export unquantized FP16 ESM2 weights instead of FP4-dequantized")
    p.add_argument("--tea-path", type=str, default=None, help="Optional local path to TEA head directory")
    p.add_argument("--calib-fasta", type=Path, default=None, help="Optional FASTA(.gz) for SmoothQuant calibration (writes v2 binary)")
    p.add_argument("--calib-n", type=int, default=64, help="Number of calibration sequences (default: 64)")
    p.add_argument("--offline", action="store_true", help="Restrict HuggingFace loading to local cache only")
    args = p.parse_args()
    export_weights(args.out, use_fp4=not args.no_fp4, tea_path=args.tea_path,
                   local_files_only=args.offline, calib_fasta=args.calib_fasta, calib_n=args.calib_n)


if __name__ == "__main__":
    main()
