#!/usr/bin/env python3
"""Verify parity and benchmark zero-flag cutea vs PyTorch tea_convert on AFDB-2048 & SCOPe40."""

import argparse
import gc
import gzip
import os
import re
import subprocess
import sys
import tempfile
from itertools import islice
from pathlib import Path

import torch
from biotite.sequence.io.fasta import FastaFile

TEA_REPO = Path(__file__).resolve().parents[1] / "tea"
if str(TEA_REPO) not in sys.path:
    sys.path.insert(0, str(TEA_REPO))

import tea.convert as tea_convert
from tea.encoding import enable_fp32_rotary as _enable_fp32_rotary_v4


def _patch_tea_compat():
    import inspect, transformers
    from transformers.models.esm import modeling_esm
    if not hasattr(modeling_esm, "EsmRotaryEmbedding"):
        tea_convert._enable_fp32_rotary = _enable_fp32_rotary_v4
    if "dtype" not in inspect.signature(transformers.PreTrainedModel.dequantize).parameters:
        _orig_deq = transformers.PreTrainedModel.dequantize
        def _deq_compat(self, dtype=None):
            m = _orig_deq(self)
            if not hasattr(modeling_esm, "EsmRotaryEmbedding"):
                _enable_fp32_rotary_v4(m)
            return m
        transformers.PreTrainedModel.dequantize = _deq_compat


_patch_tea_compat()

HEADER_RE = re.compile(r"^([^|]+)\|TH=([-\d.]+)\|TL=([-\d.]+)$")


def parse_tea_fasta(path: Path):
    records, order = {}, []
    for header, seq in FastaFile.read_iter(path):
        m = HEADER_RE.match(header)
        ident, th, tl = (m.group(1), float(m.group(2)), float(m.group(3))) if m else (header.split()[0], None, None)
        records[ident] = (seq, th, tl)
        order.append(ident)
    return order, records


def parity(ref_order, ref, test_path: Path):
    test_order, test = parse_tea_fasta(test_path)
    assert ref_order == test_order, "FASTA identifier order mismatch!"
    tot = match = 0
    th_d, tl_d = [], []
    for ident in ref_order:
        rs, rth, rtl = ref[ident]
        ts, tth, ttl = test[ident]
        assert len(rs) == len(ts), f"Length mismatch on {ident}"
        match += sum(a == b for a, b in zip(rs, ts))
        tot += len(rs)
        if rth is not None and tth is not None:
            th_d.append(abs(rth - tth))
            tl_d.append(abs(rtl - ttl))
    return 100.0 * match / tot, sum(th_d) / len(th_d), sum(tl_d) / len(tl_d)


def run_cutea(binary: Path, weights: Path, fasta: Path, out: Path, extra_args: list[str], repeat: int = 3):
    cmd = [
        str(binary.resolve()),
        f"--weights={weights.resolve()}",
        f"--fasta={fasta}",
        f"--output={out}",
        "--overwrite",
        f"--repeat={repeat}",
        "--warmup",
        *extra_args,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    times = [float(m.group(1)) for line in proc.stdout.splitlines()
             if (m := re.search(r"in ([\d.]+)s, excluding model load", line))]
    return min(times), proc.stderr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", type=Path, default=Path("cutea-bin"))
    p.add_argument("--weights", type=Path, default=Path("weights/cutea_esm2_650m_fp4.bin"))
    args = p.parse_args()

    n_gpus = torch.cuda.device_count()
    gpu_name = torch.cuda.get_device_name(0)
    cc_major, cc_minor = torch.cuda.get_device_capability(0)
    print(f"=== cuTEA Unified Verification on {n_gpus}x {gpu_name} (SM {cc_major}.{cc_minor}) ===", flush=True)

    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
        tmp = Path(tmp)

        afdb_src = TEA_REPO / "revision/data/fasta/afdb_clusters/query.aa.fasta.gz"
        afdb_fa = tmp / "afdb_2048.aa.fa"
        afdb_res = 0
        with gzip.open(afdb_src, "rt") as src, afdb_fa.open("w") as dst:
            for hdr, seq in islice(FastaFile.read_iter(src), 2048):
                dst.write(f">{hdr}\n{seq}\n")
                afdb_res += len(seq)

        scope_src = TEA_REPO / "revision/data/fasta/scope40_2_08/aa.fasta.gz"
        scope_fa = tmp / "scope40.aa.fa"
        scope_n = scope_res = 0
        with gzip.open(scope_src, "rt") as src, scope_fa.open("w") as dst:
            for hdr, seq in FastaFile.read_iter(src):
                dst.write(f">{hdr}\n{seq}\n")
                scope_n += 1
                scope_res += len(seq)

        print(f"AFDB-2048: {afdb_res:,} res | SCOPe40: {scope_n:,} chains, {scope_res:,} res", flush=True)

        conv = tea_convert.Converter(compile=False)
        conv.convert(afdb_fa, tmp / "afdb_warm.tea.fa")
        pt_afdb = conv.convert(afdb_fa, tmp / "afdb_ref.tea.fa")["seconds_excluding_model_load"]
        pt_scope = conv.convert(scope_fa, tmp / "scope_ref.tea.fa")["seconds_excluding_model_load"]
        print(f"[PyTorch eager 1-GPU] AFDB-2048={pt_afdb:.3f}s ({afdb_res/pt_afdb:,.0f} res/s) | "
              f"SCOPe40={pt_scope:.3f}s ({scope_res/pt_scope:,.0f} res/s)", flush=True)
        del conv; gc.collect(); torch.cuda.empty_cache()

        afdb_order, afdb_ref = parse_tea_fasta(tmp / "afdb_ref.tea.fa")
        scope_order, scope_ref = parse_tea_fasta(tmp / "scope_ref.tea.fa")

        out_afdb = tmp / "afdb_cutea.tea.fa"
        best_a, err_a = run_cutea(args.binary, args.weights, afdb_fa, out_afdb, ["--profile"], repeat=3)
        pct_a, th_a, tl_a = parity(afdb_order, afdb_ref, out_afdb)
        print(f"[cutea 1-GPU AFDB-2048] best={best_a:.3f}s ({afdb_res/best_a:7,.0f} res/s) "
              f"vs_eager={pt_afdb/best_a:4.2f}x | match={pct_a:.4f}% TH_mae={th_a:.5f} TL_mae={tl_a:.5f}", flush=True)
        for line in err_a.splitlines():
            if "cutea" in line or "embed=" in line or "out=" in line or "final_ln=" in line:
                print(f"  {line}", flush=True)

        out_scope = tmp / "scope_cutea.tea.fa"
        best_s, _ = run_cutea(args.binary, args.weights, scope_fa, out_scope, [], repeat=2)
        pct_s, th_s, tl_s = parity(scope_order, scope_ref, out_scope)
        print(f"[cutea 1-GPU SCOPe40  ] best={best_s:.3f}s ({scope_res/best_s:7,.0f} res/s) "
              f"vs_eager={pt_scope/best_s:4.2f}x | match={pct_s:.4f}% TH_mae={th_s:.5f} TL_mae={tl_s:.5f}", flush=True)

        if n_gpus > 1:
            out_mg = tmp / "scope_mg.tea.fa"
            best_m, _ = run_cutea(args.binary, args.weights, scope_fa, out_mg, ["--gpus=all"], repeat=2)
            pct_m, th_m, tl_m = parity(scope_order, scope_ref, out_mg)
            print(f"[cutea {n_gpus}-GPU SCOPe40  ] best={best_m:.3f}s ({scope_res/best_m:7,.0f} res/s) "
                  f"vs_eager={pt_scope/best_m:4.2f}x | match={pct_m:.4f}% TH_mae={th_m:.5f} TL_mae={tl_m:.5f}", flush=True)


if __name__ == "__main__":
    main()
