#!/usr/bin/env python3
"""Confidence-stratified parity analysis of cutea vs PyTorch tea_convert on AFDB-2048 & SCOPe40."""

import gc
import gzip
import math
import os
import re
import sys
import tempfile
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from biotite.sequence.io.fasta import FastaFile

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import cutea

TEA_REPO = Path(__file__).resolve().parents[1] / "tea"
if str(TEA_REPO) not in sys.path:
    sys.path.insert(0, str(TEA_REPO))

import tea.convert as tea_convert
from tea.encoding import enable_fp32_rotary as _enable_fp32_rotary_v4

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
A2I = {c: i for i, c in enumerate(ALPHABET)}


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


@torch.inference_mode()
def run_pytorch_detailed(seqs: list[tuple[str, str]], device: torch.device, budget: int = 8192):
    """Run exact PyTorch tea_convert model and return per-residue top1, top2, p1, p2, entropy H_i, seq TH."""
    tok, enc, head = tea_convert._load_models(device)
    enc = enc.dequantize(dtype=torch.float16).eval()

    # Sort descending by length for packed batching (same as tea_convert)
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i][1]), reverse=True)
    results = [None] * len(seqs)

    inv_ln20 = 1.0 / math.log(20.0)
    cur, cur_toks = [], 0
    batches = []
    for idx in order:
        r = len(seqs[idx][1]) + 2
        if cur and cur_toks + r > budget:
            batches.append(cur); cur = []; cur_toks = 0
        cur.append(idx); cur_toks += r
    if cur:
        batches.append(cur)

    for b in batches:
        chunk = [seqs[i][1] for i in b]
        enc_in = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
        enc_in = {k: v.to(device) for k, v in enc_in.items()}
        out = enc(**enc_in).last_hidden_state
        for bi, idx in enumerate(b):
            L = len(seqs[idx][1])
            emb = out[bi, 1:1 + L].half().float()
            logits = head(emb)
            probs = F.softmax(logits, dim=-1)
            top2_p, top2_i = torch.topk(probs, k=2, dim=-1)
            ent = (-(probs * probs.clamp(min=1e-12).log()).sum(dim=-1) * inv_ln20).clamp(0.0, 1.0)
            results[idx] = (
                top2_i[:, 0].cpu().numpy().astype(np.uint8),
                top2_i[:, 1].cpu().numpy().astype(np.uint8),
                top2_p[:, 0].cpu().numpy().astype(np.float32),
                top2_p[:, 1].cpu().numpy().astype(np.float32),
                ent.cpu().numpy().astype(np.float32),
            )
    del tok, enc, head
    gc.collect()
    torch.cuda.empty_cache()
    return results


def analyze(name: str, seqs: list[tuple[str, str]], ref_res, cutea_fasta: Path):
    HEADER_RE = re.compile(r"^([^|]+)\|TH=([-\d.]+)\|TL=([-\d.]+)$")
    c_map = {}
    for hdr, s in FastaFile.read_iter(cutea_fasta):
        m = HEADER_RE.match(hdr)
        ident = m.group(1) if m else hdr.split()[0]
        th = float(m.group(2)) if m else 0.0
        c_map[ident] = (np.fromiter((A2I[ch] for ch in s), dtype=np.uint8, count=len(s)), th)

    top1_all, top2_all, p1_all, p2_all, ent_all, cut_all = [], [], [], [], [], []
    seq_th_ref, seq_th_cut, seq_match = [], [], []
    for (hdr, _), (t1, t2, p1, p2, ent) in zip(seqs, ref_res):
        ident = hdr.split()[0]
        cs, cth = c_map[ident]
        assert len(cs) == len(t1)
        top1_all.append(t1); top2_all.append(t2)
        p1_all.append(p1); p2_all.append(p2)
        ent_all.append(ent); cut_all.append(cs)
        seq_th_ref.append(float(ent.mean()))
        seq_th_cut.append(cth)
        seq_match.append(float((t1 == cs).mean()))

    top1 = np.concatenate(top1_all)
    top2 = np.concatenate(top2_all)
    p1 = np.concatenate(p1_all)
    p2 = np.concatenate(p2_all)
    ent = np.concatenate(ent_all)
    cut = np.concatenate(cut_all)
    eq = (top1 == cut)
    eq_top2 = eq | (top2 == cut)
    margin = p1 - p2

    seq_th_ref = np.array(seq_th_ref)
    seq_th_cut = np.array(seq_th_cut)
    seq_match = np.array(seq_match)

    print(f"\n================ {name} ({len(seqs):,} seqs, {len(top1):,} residues) ================", flush=True)
    print(f"Overall exact top-1 match : {100.0 * eq.mean():.4f}% ({(~eq).sum():,} / {len(eq):,} differ)", flush=True)
    print(f"Overall top-2 match       : {100.0 * eq_top2.mean():.4f}% "
          f"({100.0 * (top2[~eq] == cut[~eq]).mean():.2f}% of diffs pick PyTorch's #2 runner-up!)", flush=True)
    r_th = float(np.corrcoef(seq_th_ref, seq_th_cut)[0, 1])
    print(f"Sequence TH correlation r : {r_th:.6f}  (MAE={np.abs(seq_th_ref - seq_th_cut).mean():.5f})", flush=True)

    print("\n--- Disagreement vs Agreement Confidence Profile ---", flush=True)
    print(f"  Agreeing residues   (n={eq.sum():>9,}): mean H={ent[eq].mean():.4f} (med {np.median(ent[eq]):.4f}), "
          f"mean p1={p1[eq].mean():.4f}, mean (p1-p2)={margin[eq].mean():.4f}", flush=True)
    print(f"  Disagreeing residues(n={(~eq).sum():>9,}): mean H={ent[~eq].mean():.4f} (med {np.median(ent[~eq]):.4f}), "
          f"mean p1={p1[~eq].mean():.4f}, mean (p1-p2)={margin[~eq].mean():.4f} (med {np.median(margin[~eq]):.4f})", flush=True)

    print("\n--- Match Rate by Per-Residue Entropy H_i (lower H = more confident) ---", flush=True)
    for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        m = ent < thr
        if m.sum() > 0:
            print(f"  H_i < {thr:4.2f}  ({100.0 * m.mean():5.1f}% of residues, n={m.sum():>9,}): "
                  f"exact={100.0 * eq[m].mean():.4f}%  top2={100.0 * eq_top2[m].mean():.4f}%", flush=True)
    m_hi = ent >= 0.50
    if m_hi.sum() > 0:
        print(f"  H_i >= 0.50 ({100.0 * m_hi.mean():5.1f}% of residues, n={m_hi.sum():>9,}): "
              f"exact={100.0 * eq[m_hi].mean():.4f}%  top2={100.0 * eq_top2[m_hi].mean():.4f}%", flush=True)

    print("\n--- Match Rate by Top-1 Softmax Probability p_1 ---", flush=True)
    for thr in [0.99, 0.95, 0.90, 0.80, 0.70, 0.50]:
        m = p1 >= thr
        if m.sum() > 0:
            print(f"  p_1 >= {thr:4.2f} ({100.0 * m.mean():5.1f}% of residues, n={m.sum():>9,}): "
                  f"exact={100.0 * eq[m].mean():.4f}%  diffs={(~eq[m]).sum():,}", flush=True)
    m_lo = p1 < 0.50
    if m_lo.sum() > 0:
        print(f"  p_1 <  0.50 ({100.0 * m_lo.mean():5.1f}% of residues, n={m_lo.sum():>9,}): "
              f"exact={100.0 * eq[m_lo].mean():.4f}%  top2={100.0 * eq_top2[m_lo].mean():.4f}%", flush=True)

    print("\n--- Match Rate by Sequence Confidence Header TH (mean entropy) ---", flush=True)
    for thr in [0.15, 0.20, 0.25, 0.30, 0.40]:
        sm = seq_th_ref < thr
        if sm.sum() > 0:
            # residue-weighted match across confident sequences
            res_eq = np.concatenate([t == c for keep, t, c in zip(sm, top1_all, cut_all) if keep])
            print(f"  seq TH < {thr:4.2f} ({100.0 * sm.mean():5.1f}% of seqs, n={sm.sum():>6,}): "
                  f"res_match={100.0 * res_eq.mean():.4f}%  mean_seq_match={100.0 * seq_match[sm].mean():.4f}%", flush=True)


def main():
    device = torch.device("cuda")
    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as tmp:
        tmp = Path(tmp)

        afdb_src = TEA_REPO / "revision/data/fasta/afdb_clusters/query.aa.fasta.gz"
        afdb_seqs = []
        afdb_fa = tmp / "afdb_2048.aa.fa"
        with gzip.open(afdb_src, "rt") as src, afdb_fa.open("w") as dst:
            for hdr, seq in islice(FastaFile.read_iter(src), 2048):
                afdb_seqs.append((hdr, seq))
                dst.write(f">{hdr}\n{seq}\n")

        scope_src = TEA_REPO / "revision/data/fasta/scope40_2_08/aa.fasta.gz"
        scope_seqs = []
        scope_fa = tmp / "scope40.aa.fa"
        with gzip.open(scope_src, "rt") as src, scope_fa.open("w") as dst:
            for hdr, seq in FastaFile.read_iter(src):
                scope_seqs.append((hdr, seq))
                dst.write(f">{hdr}\n{seq}\n")

        # Run cutea Python package on both datasets
        with cutea.Converter(weights=ROOT / "weights/cutea_esm2_650m_fp4.bin", device="cuda") as conv:
            for fa, out in [(afdb_fa, tmp / "afdb.tea.fa"), (scope_fa, tmp / "scope.tea.fa")]:
                conv.convert_fasta(fa, out, overwrite=True)

        # Detailed PyTorch reference on AFDB-2048 and SCOPe40
        afdb_ref = run_pytorch_detailed(afdb_seqs, device)
        analyze("AFDB-2048", afdb_seqs, afdb_ref, tmp / "afdb.tea.fa")

        scope_ref = run_pytorch_detailed(scope_seqs, device)
        analyze("SCOPe40", scope_seqs, scope_ref, tmp / "scope.tea.fa")


if __name__ == "__main__":
    main()
