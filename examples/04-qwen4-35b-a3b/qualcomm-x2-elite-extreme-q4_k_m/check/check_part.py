# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Run one program of one subpart on the NPU and compare its output per token with llama.cpp on the CPU.

The subpart gets the CPU's hidden state before its first layer as input, runs over the tokens in program-sized
steps with its states carried, and its output is compared with the CPU's hidden state after its last layer. Every
repeat starts from the same states, so repeats must give identical bytes.

Needs ARM64 Python (the host library is ARM64) with numpy and llama.cpp's gguf-py, and the reference files of
dump_ref.exe. Run env.ps1 first. Example:

    python check\\check_part.py --gguf $MODEL_GGUF --ref $OUT\\ref --part 4 --program decode --tokens 512
"""
from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import os
import sys
from pathlib import Path

import numpy as np


def read_manifest(path: Path):
    chunks, derived, weights, programs = [], [], [], []
    for line in path.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "chunk":
            chunks.append((int(t[1]), int(t[2])))
        elif t[0] == "derived":
            derived.append(tuple(map(int, t[1:4])))
        elif t[0] == "weight":
            weights.append((t[1], int(t[2]), int(t[3])))
        elif t[0] == "program":
            programs.append({"index": int(t[1]), "rows": int(t[2]), "name": t[3], "args": []})
        elif t[0] == "arg" and programs:
            programs[-1]["args"].append({"name": t[1], "kind": t[2], "bytes": int(t[3]), "init": int(t[4])})
    return chunks, derived, weights, programs


def result_name(program) -> str:
    """``layer_<last layer>_0``, or ``logits`` for the part that holds the LM head."""
    return next(a["name"] for a in program["args"] if a["kind"] == "result")


def result_layer(program) -> int:
    return int(result_name(program).split("_")[1])


def main() -> int:
    env_out = os.environ.get("FLAGMEGA_WORK_DIR")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path(env_out) if env_out else None, help="$OUT of env.ps1")
    p.add_argument("--model-dir", default="qwen4-35b-a3b")
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--library", type=Path, help="default: the library in $OUT\\MODEL_DIR\\stage")
    p.add_argument("--ref", type=Path, required=True, help="directory written by dump_ref.exe")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--program", default="decode", help="decode, prefill1024 or prefill512")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--repeat", type=int, default=2)
    a = p.parse_args()
    if a.out is None:
        p.error("--out is required when env.ps1 has not been run")
    lib = a.library or next((a.out / a.model_dir / "stage").glob("lib*_ggml.so"))

    import gguf  # llama.cpp's gguf-py

    parts_txt = (a.out / a.model_dir / "parts.txt").read_text().splitlines()
    parts = [Path(line.strip()) for line in parts_txt if line.strip()]
    manifests = [read_manifest(d / "assets" / "ggml" / "manifest.txt") for d in parts]
    chunks, derived, weights, programs = manifests[a.part]
    prog = next(pr for pr in programs if pr["name"].rsplit("-s", 1)[0] == a.program)
    # The provider numbers programs across subparts in parts.txt order.
    program_id = sum(len(m[3]) for m in manifests[: a.part]) + prog["index"]
    has_head = result_name(prog) == "logits"
    mdir = parts[a.part] / "assets" / "ggml"
    init = (mdir / "init.bin").read_bytes() if (mdir / "init.bin").exists() else b""
    der = (mdir / "derived.bin").read_bytes()

    T, rows = a.tokens, prog["rows"]
    if T % rows:
        p.error(f"--tokens must be a multiple of {rows} for {prog['name']}")

    n_ref = (a.ref / "tokens.i32").stat().st_size // 4
    if n_ref < T:
        p.error(f"the reference has {n_ref} tokens; dump at least {T}")

    def ref(name):  # one row per token
        return np.fromfile(a.ref / f"{name}.f32", np.float32).reshape(n_ref, -1)[:T]

    def hidden(layer):  # llama.cpp names a layer's output l_last in Qwen4 and l_out in the other models
        return ref(next(n for n in (f"l_last-{layer}", f"l_out-{layer}") if (a.ref / f"{n}.f32").exists()))

    if a.part:
        x_ref = hidden(result_layer(manifests[a.part - 1][3][0]))
    elif any(x["name"] == "input_ids" for x in prog["args"]):
        x_ref = np.fromfile(a.ref / "tokens.i32", np.int32)[:T]
    else:
        x_ref = ref("model.input_embed")
    if has_head:  # one row of logits per call: the last token's
        gold = ref("result_output")[rows - 1::rows]
    else:
        gold = hidden(result_layer(prog))
    has_ple = any(x["name"] == "ple_rows" for x in prog["args"])
    ple_ref = ref("ple_embd") if has_ple else None

    os.add_dll_directory(os.environ["ADSP_LIBRARY_PATH"].split(";")[-1])  # the NPU driver directory, from env.ps1
    os.add_dll_directory(str(a.out))
    d = C.CDLL(str(a.out / "flagmega_hexagon_host.dll"))
    P = C.POINTER
    d.fmh_open.argtypes = [C.c_int, C.c_char_p, C.c_uint, P(C.c_int)]
    d.fmh_alloc.argtypes = [C.c_int, C.c_size_t, P(C.c_int), P(C.c_void_p)]
    d.fmh_set_host_access.argtypes = [C.c_int, C.c_void_p, C.c_int]
    d.fmh_launch_program.argtypes = [C.c_int, C.c_uint, C.c_int, P(C.c_int), P(C.c_ulonglong), P(C.c_int),
                                     P(C.c_ulonglong), P(C.c_double)]
    loader = C.c_int(-1)
    rc = d.fmh_open(0, str(lib).encode(), 64 << 20, C.byref(loader))
    if rc:
        sys.exit(f"fmh_open failed: {rc}, loader {loader.value}")

    def alloc(n):
        fd, addr = C.c_int(-1), C.c_void_p(0)
        if d.fmh_alloc(0, max(n, 128), C.byref(fd), C.byref(addr)):
            sys.exit(f"fmh_alloc({n}) failed")
        return fd.value, addr

    # Weight chunks: GGUF tensors as they are, plus the derived (repacked) data, at the manifest's offsets.
    tensors = {t.name: t for t in gguf.GGUFReader(str(a.gguf)).tensors}
    chunk_bufs = []
    for lo, hi in chunks:
        fd, addr = alloc(hi - lo)
        C.memset(addr.value, 0, hi - lo)
        for off, n, src in derived:
            if lo <= off and off + n <= hi:
                C.memmove(addr.value + off - lo, der[src:src + n], n)
        for name, off, n in weights:
            if lo <= off and off + n <= hi:
                C.memmove(addr.value + off - lo, tensors[name].data.ctypes.data, n)
        d.fmh_set_host_access(0, addr, 0)
        chunk_bufs.append((fd, addr))

    bufs = []  # [arg, fd, address, initial bytes]
    for x in prog["args"]:
        if x["kind"] == "pool.rdata":
            bufs.append([x, *chunk_bufs[0], None])
            continue
        fd, addr = alloc(x["bytes"])
        initial = np.zeros(x["bytes"], np.uint8)
        if x["init"] >= 0:
            initial[:] = np.frombuffer(init[x["init"]:x["init"] + x["bytes"]], np.uint8)
        bufs.append([x, fd, addr, initial])
    for fd, addr in chunk_bufs[1:]:
        bufs.append([{"name": "rdata", "kind": "pool.rdata"}, fd, addr, None])
    by_name = {b[0]["name"]: b for b in bufs}
    result = next(b for b in bufs if b[0]["kind"] == "result")
    inp = next(b for b in bufs if b[0]["kind"] == "input")

    def put(b, v):
        d.fmh_set_host_access(0, b[2], 1)
        C.memmove(b[2].value, np.ascontiguousarray(v).ctypes.data, v.nbytes)
        d.fmh_set_host_access(0, b[2], 0)

    def get(b, shape):
        d.fmh_set_host_access(0, b[2], 1)
        v = np.ctypeslib.as_array(C.cast(b[2], P(C.c_float)), (b[0]["bytes"] // 4,)).copy().reshape(shape)
        d.fmh_set_host_access(0, b[2], 0)
        return v

    n = len(bufs)
    fds = (C.c_int * n)(*[b[1] for b in bufs])
    offsets = (C.c_ulonglong * n)()
    first, hashes, dsp_us = None, [], 0
    for rep in range(a.repeat):
        for b in bufs:
            if b[3] is not None and b[0]["kind"] in ("state", "param"):
                put(b, b[3])
        out = []
        for s in range(0, T, rows):
            put(inp, x_ref[s:s + rows])
            if ple_ref is not None:
                put(by_name["ple_rows"], ple_ref[s:s + rows])
            entry, du, hu = C.c_int(-1), C.c_ulonglong(), C.c_double()
            rc = d.fmh_launch_program(0, program_id, n, fds, offsets, C.byref(entry), C.byref(du), C.byref(hu))
            if rc or entry.value:
                sys.exit(f"launch failed at token {s}: rc {rc}, entry {entry.value}")
            dsp_us += du.value
            out.append(get(result, (1 if has_head else rows, -1)))
        out = np.concatenate(out)
        hashes.append(hashlib.sha1(out.tobytes()).hexdigest()[:8])
        if first is None:
            first = out
        elif hashes[-1] != hashes[0]:
            bad = np.flatnonzero((out != first).any(1))
            print(f"  repeat {rep} differs from repeat 0 in {len(bad)} tokens, first {bad[:8].tolist()}")

    err = np.linalg.norm(first - gold, axis=1) / np.linalg.norm(gold, axis=1)
    worst = np.argsort(-np.nan_to_num(err, nan=np.inf))[:5]
    print(f"part {a.part} {prog['name']} ({'logits' if has_head else 'layers to %d' % result_layer(prog)}), {T} tokens: {dsp_us / a.repeat / 1000:.1f} ms on the NPU, "
          f"repeats {'identical' if len(set(hashes)) == 1 else 'DIFFER'} {hashes}")
    print(f"  vs CPU, relative error per token: median {np.median(err):.3g}, p99 {np.quantile(err, .99):.3g}, "
          f"max {np.nanmax(err):.3g}; worst tokens {[(int(i), round(float(err[i]), 3)) for i in worst]}")
    if has_head:
        print(f"  same most likely token as the CPU: {int((first.argmax(1) == gold.argmax(1)).sum())} of {len(gold)}")
    return 0 if len(set(hashes)) == 1 and np.isfinite(err).all() else 1


if __name__ == "__main__":
    sys.exit(main())
