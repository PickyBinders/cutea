#!/usr/bin/env python3
"""Zero-PyTorch verification & benchmark suite for the pip-installed cutea package.

Uses ONLY Python standard library + cutea (asserts torch & numpy are NOT installed).
"""

from __future__ import annotations

import argparse
import gzip
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# 1. Prove zero torch dependency in this environment!
for forbidden in ("torch", "numpy", "transformers", "bitsandbytes"):
    try:
        __import__(forbidden)
        raise SystemExit(f"ERROR: {forbidden!r} is unexpectedly importable in zero-torch test venv!")
    except ModuleNotFoundError:
        pass

import cutea

HEADER_RE = re.compile(r"^([^|]+)\|TH=([-\d.]+)\|TL=([-\d.]+)$")
TEA_CHARS = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta_gz(path: Path, limit: int) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    cur_id: str | None = None
    chunks: list[str] = []
    with gzip.open(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_id is not None:
                    records.append((cur_id, "".join(chunks)))
                    if len(records) >= limit:
                        return records
                cur_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if cur_id is not None and len(records) < limit:
        records.append((cur_id, "".join(chunks)))
    return records


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    with path.open("w") as f:
        for ident, seq in records:
            f.write(f">{ident}\n{seq}\n")


def parse_tea_fasta(path: Path) -> list[tuple[str, str, float | None, float | None]]:
    out: list[tuple[str, str, float | None, float | None]] = []
    cur_hdr: str | None = None
    chunks: list[str] = []

    def flush() -> None:
        if cur_hdr is None:
            return
        m = HEADER_RE.match(cur_hdr)
        if m:
            out.append((m.group(1), "".join(chunks), float(m.group(2)), float(m.group(3))))
        else:
            out.append((cur_hdr.split()[0], "".join(chunks), None, None))

    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                flush()
                cur_hdr = line[1:]
                chunks = []
            else:
                chunks.append(line)
    flush()
    return out


def compare_results(a: list[cutea.TeaResult], b: list[cutea.TeaResult]) -> tuple[float, float, float]:
    assert len(a) == len(b)
    tot = match = 0
    th_d, tl_d = [], []
    for ra, rb in zip(a, b):
        assert len(ra.sequence) == len(rb.sequence)
        match += sum(x == y for x, y in zip(ra.sequence, rb.sequence))
        tot += len(ra.sequence)
        if ra.entropy is not None and rb.entropy is not None:
            th_d.append(abs(ra.entropy - rb.entropy))
        if ra.likelihood is not None and rb.likelihood is not None:
            tl_d.append(abs(ra.likelihood - rb.likelihood))
    return 100.0 * match / tot, sum(th_d) / max(1, len(th_d)), sum(tl_d) / max(1, len(tl_d))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--afdb-gz", type=Path, required=True)
    p.add_argument("--cpu-n", type=int, default=64)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--save-cpu-fasta", type=Path, default=None)
    p.add_argument("--save-gpu-fasta", type=Path, default=None)
    p.add_argument("--save-input-fasta", type=Path, default=None)
    args = p.parse_args()

    print("=== Zero-PyTorch cuTEA Package Verification ===", flush=True)
    print(f"Python: {sys.version.split()[0]} (verified NO torch/numpy/transformers/bitsandbytes installed)", flush=True)
    print(f"cutea {cutea.__version__} | has_cuda={cutea.has_cuda()} | cuda_gpus={cutea.cuda_device_count()} | cpu_threads={cutea.cpu_thread_count()}", flush=True)
    assert cutea.has_cuda(), "Expected CUDA GPU on A100 test node"

    records_2048 = read_fasta_gz(args.afdb_gz, 2048)
    records_cpu = records_2048[: args.cpu_n]
    seqs_cpu = [s for _, s in records_cpu]
    res_2048 = sum(len(s) for _, s in records_2048)
    res_cpu = sum(len(s) for s in seqs_cpu)
    print(f"Loaded AFDB-2048 ({res_2048:,} res) and CPU subset N={len(records_cpu)} ({res_cpu:,} res)", flush=True)

    with tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR")) as td:
        tmp = Path(td)
        fa_2048 = tmp / "afdb_2048.aa.fa"
        fa_cpu = args.save_input_fasta or (tmp / "afdb_cpu.aa.fa")
        write_fasta(fa_2048, records_2048)
        write_fasta(fa_cpu, records_cpu)

        # 2. Test CUDA backend via device="auto"
        t0 = time.perf_counter()
        with cutea.Converter(weights=args.weights, device="auto") as gpu_conv:
            gpu_load = time.perf_counter() - t0
            print(f"[GPU auto] {gpu_conv.backend_info} (load={gpu_load:.2f}s)", flush=True)
            assert gpu_conv.backend == "cuda"

            # Warmup + in-memory convert_sequences
            gpu_res_cpu = gpu_conv.convert_sequences(seqs_cpu)
            assert len(gpu_res_cpu) == len(seqs_cpu)
            for seq, res in zip(seqs_cpu, gpu_res_cpu):
                assert len(res.sequence) == len(seq)
                assert set(res.sequence).issubset(TEA_CHARS)
                assert res.entropy is not None and 0.0 <= res.entropy <= 1.0
                assert res.likelihood is not None

            # FASTA benchmark on AFDB-2048 (warmed up)
            out_gpu_2048 = tmp / "afdb_2048_gpu.tea.fa"
            gpu_conv.convert_fasta(fa_2048, out_gpu_2048, overwrite=True)
            best_gpu = min(
                gpu_conv.convert_fasta(fa_2048, out_gpu_2048, overwrite=True)["seconds"]
                for _ in range(3)
            )
            print(f"[GPU AFDB-2048] best={best_gpu:.3f}s ({res_2048 / best_gpu:,.0f} res/s)", flush=True)

            if args.save_gpu_fasta:
                gpu_conv.convert_fasta(fa_cpu, args.save_gpu_fasta, overwrite=True)

        # 3. Test CPU backend via device="cpu"
        t0 = time.perf_counter()
        with cutea.Converter(weights=args.weights, device="cpu", threads=args.threads) as cpu_conv:
            cpu_load = time.perf_counter() - t0
            print(f"[CPU explicit] {cpu_conv.backend_info} (load+quant={cpu_load:.2f}s)", flush=True)
            assert cpu_conv.backend == "cpu"

            # Warmup on 4 seqs, then timed convert_sequences on full CPU subset
            _ = cpu_conv.convert_sequences(seqs_cpu[:4])
            t1 = time.perf_counter()
            cpu_res_cpu = cpu_conv.convert_sequences(seqs_cpu)
            dt_cpu = time.perf_counter() - t1
            print(
                f"[CPU N={len(seqs_cpu)} ({res_cpu:,} res), {args.threads} threads] "
                f"{dt_cpu:.3f}s ({res_cpu / dt_cpu:,.1f} res/s, {dt_cpu / len(seqs_cpu) * 1000:.1f} ms/seq)",
                flush=True,
            )

            pct_gc, th_gc, tl_gc = compare_results(gpu_res_cpu, cpu_res_cpu)
            print(
                f"[GPU vs CPU parity on N={len(seqs_cpu)}] exact={pct_gc:.4f}% | "
                f"TH_mae={th_gc:.6f} | TL_mae={tl_gc:.6f}",
                flush=True,
            )
            assert pct_gc > 98.0, f"GPU vs CPU parity too low: {pct_gc:.4f}%"

            if args.save_cpu_fasta:
                cpu_conv.convert_fasta(fa_cpu, args.save_cpu_fasta, overwrite=True)

            # Verify invalid characters raise RuntimeError cleanly on CPU
            try:
                cpu_conv.convert_sequences(["ACDEF123"])
                raise AssertionError("Expected RuntimeError on non-ASCII/digit amino acid")
            except RuntimeError:
                pass

        # 4. Thread scaling test (1, 4, 8, 16 threads) on 16 seqs
        seqs_16 = seqs_cpu[:16]
        res_16 = sum(len(s) for s in seqs_16)
        print(f"[CPU thread scaling on 16 seqs ({res_16:,} res)]", flush=True)
        for nt in [1, 4, 8, args.threads]:
            if nt > args.threads:
                continue
            with cutea.Converter(weights=args.weights, device="cpu", threads=nt) as c_nt:
                _ = c_nt.convert_sequences(seqs_16[:2])
                t1 = time.perf_counter()
                _ = c_nt.convert_sequences(seqs_16)
                dt = time.perf_counter() - t1
                print(f"  threads={nt:2d}: {dt:.3f}s ({res_16 / dt:7,.1f} res/s)", flush=True)

        # 5. Test CLI + automatic CPU fallback when CUDA_VISIBLE_DEVICES=""
        fa_16 = tmp / "afdb_16.aa.fa"
        write_fasta(fa_16, records_cpu[:16])
        cutea_bin = Path(sys.executable).parent / "cutea"

        # --info
        info_out = subprocess.run([str(cutea_bin), "--info"], capture_output=True, text=True, check=True)
        print("[CLI --info]\n" + info_out.stdout.strip(), flush=True)

        # Auto -> GPU
        out_cli_gpu = tmp / "cli_gpu.tea.fa"
        r_gpu = subprocess.run(
            [str(cutea_bin), f"--weights={args.weights}", "-f", str(fa_16), "-o", str(out_cli_gpu), "--overwrite"],
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[CLI auto->GPU] {r_gpu.stderr.strip()} | {r_gpu.stdout.strip()}", flush=True)
        assert "cuda:" in r_gpu.stderr

        # Auto -> CPU fallback (CUDA_VISIBLE_DEVICES="")
        env_no_gpu = dict(os.environ)
        env_no_gpu["CUDA_VISIBLE_DEVICES"] = ""
        out_cli_cpu = tmp / "cli_cpu.tea.fa"
        r_cpu = subprocess.run(
            [
                str(cutea_bin),
                f"--weights={args.weights}",
                "-f",
                str(fa_16),
                "-o",
                str(out_cli_cpu),
                f"--threads={args.threads}",
                "--overwrite",
            ],
            env=env_no_gpu,
            capture_output=True,
            text=True,
            check=True,
        )
        print(f"[CLI auto->CPU fallback] {r_cpu.stderr.strip()} | {r_cpu.stdout.strip()}", flush=True)
        assert "cpu:" in r_cpu.stderr

        parsed_gpu = parse_tea_fasta(out_cli_gpu)
        parsed_cpu = parse_tea_fasta(out_cli_cpu)
        assert [x[0] for x in parsed_gpu] == [x[0] for x in parsed_cpu]
        assert len(parsed_cpu) == 16
        print("ALL ZERO-TORCH PACKAGE & FALLBACK TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
