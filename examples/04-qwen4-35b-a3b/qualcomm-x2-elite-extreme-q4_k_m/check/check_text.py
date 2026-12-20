"""Compare the next-token distribution of the whole model on the NPU with llama.cpp on the CPU.

check_part.py runs one subpart on full chunks. This runs llama-server, so it also covers what connects the subparts:
the KV cache, chunk planning, prompts that do not fill a chunk, and the row the LM head reads. Run env.ps1 first, then:

    python check\\check_text.py --bin $BIN --model $Model --gguf $MODEL_GGUF TEXT.txt

TEXT.txt: at least 1100 tokens. "prefill" processes each prompt from the start, "decode" one token at a time.
Needs the standard library only. One NPU process at a time.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PORT = 8099
LENGTHS = range(560, 1120, 35)  # none fills a 512 or 1024 chunk
MODELS = Path(__file__).resolve().parents[4] / "scripts" / "hexagon_provider" / "models"


def post(path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.load(reply)


def wait_until_ready(server, seconds=600):
    end = time.time() + seconds
    while time.time() < end:
        if server.poll() is not None:
            sys.exit(f"llama-server exited with {server.returncode}")
        try:
            if post("/health", timeout=5).get("status") == "ok":
                return
        except OSError:
            pass
        time.sleep(2)
    sys.exit("llama-server did not become ready")


def distributions(args, mode, log):
    """{(text, prompt length): {token: log-probability of the 20 most likely}}"""
    spec = json.loads((MODELS / f"{args.model}-q4_k_m.json").read_text())
    place = [f"{pattern}=CPU" for pattern in spec["cpu_tensors"]]
    if not spec["host_embedding"]:
        place.append(r"^token_embd\.weight=FlagOS:Hexagon:0")
    env = dict(os.environ)
    if mode == "cpu":
        env.pop("GGML_BACKEND_PATH", None)
        device = ["-dev", "none", "-ngl", "0"]
    else:
        device = ["-dev", "FlagOS:Hexagon:0", "-ngl", "99", "-ot", ",".join(place)]
    command = [str(args.bin / "llama-server.exe"), "-m", str(args.gguf), "-t", "12", "-b", "1024",
               "-ub", "1" if mode == "decode" else "1024", "-fa", "on", "-fit", "off", "-lzm", "on",
               "-c", str(spec["context"]), "-np", "1", "--host", "127.0.0.1", "--port", str(PORT), *device]
    server = subprocess.Popen(command, env=env, stdout=log, stderr=log)
    try:
        wait_until_ready(server)
        found = {}
        for text in args.texts:
            ids = post("/tokenize", {"content": text.read_text(encoding="utf-8")})["tokens"]
            if len(ids) < LENGTHS[-1]:
                sys.exit(f"{text} has {len(ids)} tokens; {LENGTHS[-1]} are needed")
            for length in LENGTHS:
                reply = post("/completion", {"prompt": ids[:length], "n_predict": 1, "temperature": 0, "n_probs": 20,
                                             "cache_prompt": mode != "prefill", "ignore_eos": True})
                # llama-server gives no probabilities when the next token is part of a character.
                for step in reply.get("completion_probabilities", []):
                    found[text.name, length] = {p["id"]: p["logprob"] for p in step["top_logprobs"]}
        return found
    finally:
        server.kill()
        server.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("texts", type=Path, nargs="+")
    parser.add_argument("--bin", type=Path, required=True, help="$BIN of env.ps1")
    parser.add_argument("--model", required=True, help="the -Model of setup.ps1")
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--log", type=Path, default=Path("check_text.log"))
    args = parser.parse_args()
    ok = True
    with args.log.open("w") as log:
        reference = distributions(args, "cpu", log)
        for mode in ("prefill", "decode"):
            found = distributions(args, mode, log)
            keys = reference.keys() & found.keys()
            if not keys:
                sys.exit(f"{mode}: no distributions; see {args.log}")
            same = sum(max(reference[k], key=reference[k].get) == max(found[k], key=found[k].get) for k in keys)
            kl = [sum(math.exp(p) * (p - found[k].get(token, min(found[k].values())))
                      for token, p in reference[k].items()) for k in keys]
            good = same >= 0.8 * len(keys) and sum(kl) / len(kl) < 0.15
            ok &= good
            print(f"{mode}: same most likely token as the CPU at {same} of {len(keys)} places, "
                  f"KL divergence mean {sum(kl) / len(kl):.4f}, max {max(kl):.4f}: {'ok' if good else 'FAILED'}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
