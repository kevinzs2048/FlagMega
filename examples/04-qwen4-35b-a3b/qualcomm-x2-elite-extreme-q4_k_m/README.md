# Qwen4-35B-A3B Q4_K_M on Snapdragon X2 Elite Extreme (Hexagon v81 NPU)

Run `Qwen4-35B-A3B-Q4_K_M.gguf` with unmodified llama.cpp on Windows on Arm. All 40 decoder layers run on the
Hexagon NPU, for prefill and for decode, in a library that FlagMega compiles. llama.cpp loads that library
through the `ggml-flagos` backend.

```
llama-server / llama-cli / llama-bench          unmodified llama.cpp
  ├─ ggml-cpu.dll        token embedding, per-layer embedding (PLE), hc_head, output
  └─ ggml-flagos.dll     device FlagOS:Hexagon:0, 40 layers
       ├─ flagmega_rt.dll, flagmega_hexagon_host.dll     prefill planner, FastRPC transport
       └─ libqwen4_35b_ggml.so                           compiled by FlagMega, runs on the NPU
            15 subparts x 3 programs: decode (1 token), prefill 1024, prefill 512
```

llama.cpp owns the weights and the KV cache. The compiled library holds code only, so the GGUF file is needed at
run time too.

## Requirements

Checked on this machine; other configurations are untested.

| | |
| --- | --- |
| SoC | Snapdragon X2 Elite Extreme X2E94100 (Hexagon v81, 8 MiB VTCM) |
| Memory | 48 GB. The model does not fit the NPU's memory limit on a 32 GB machine with these settings. |
| Free disk | 35 GB for the GGUF file and about 30 GB during the build |
| OS | Windows 11 ARM64, with the Hexagon NPU driver (`qcnspmcdm*` in the driver store) |

Install:

- [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) 6.7.0.0 with Hexagon Tools 21.0.04
- Visual Studio 2022 Build Tools with the C++ ARM64 tools
- Windows SDK and WDK 10.0.26100 (for `signtool.exe` and `Inf2Cat.exe`)
- LLVM (`clang-cl`; 22.1.8 was used), CMake, Ninja, Git
- **x64** Python 3.10 or 3.11. The compiler needs `ortools`, which has no Windows ARM64 wheel; x64 Python runs
  under emulation. Nothing at run time uses Python.

All commands below are for Windows PowerShell. `D:\fm` stands for any directory on an NVMe drive.

There are four steps: enable test signing (once), clone the sources, run `setup.ps1`, run `run.ps1`.

## 1. Test signing (once, as administrator)

Windows loads a library onto the NPU only with a trusted signature. For a library you compile yourself, that means
test-signing mode and a certificate of your own.

> Test-signing mode lets Windows load drivers signed with test certificates, and the commands below make this
> machine trust a new certificate. Use a development machine. Secure Boot must be off for
> `bcdedit` to accept the setting. If BitLocker is on, have the recovery key ready before changing Secure Boot.

```powershell
bcdedit /set testsigning on
$cert = New-SelfSignedCertificate -Type CodeSigningCert -Subject "CN=FlagMega Hexagon Test" `
    -CertStoreLocation Cert:\CurrentUser\My -NotAfter (Get-Date).AddYears(5)
Export-Certificate -Cert $cert -FilePath "$env:TEMP\flagmega.cer"
Import-Certificate "$env:TEMP\flagmega.cer" -CertStoreLocation Cert:\LocalMachine\Root
Import-Certificate "$env:TEMP\flagmega.cer" -CertStoreLocation Cert:\LocalMachine\TrustedPublisher
Restart-Computer
```

Run it as the user that will build: `build.py` finds the certificate in that user's store by its name.
To undo it later, run `bcdedit /set testsigning off` and delete the certificate from the three stores.

## 2. Get the sources

```powershell
$Root = "D:\fm"; mkdir $Root; cd $Root
git clone https://github.com/flagos-ai/FlagMega.git
git clone https://github.com/flagos-ai/ggml-flagos.git
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout d264076
mkdir out\models
```

llama.cpp changes its backend interface often; `d264076` is the revision this was checked with. The NPU device comes
from the `hexagon` provider of ggml-flagos; `setup.ps1` stops if your clone does not have it.

Put `Qwen4-35B-A3B-Q4_K_M.gguf` (34.7 GiB) into `D:\fm\out\models`, or pass `-Gguf <path>` to both scripts below.
The compiled library fits the tensor types of one file: the one used here is 37,308,182,816 bytes, SHA-256
`e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7`.

## 3. Build

```powershell
Set-ExecutionPolicy -Scope Process Bypass
cd D:\fm\FlagMega\examples\04-qwen4-35b-a3b\qualcomm-x2-elite-extreme-q4_k_m
.\setup.ps1 -Python C:\path\to\x64\python.exe
```

Give the path of your x64 Python. Add `-Sdk <path>` if the Hexagon SDK is not in `C:\Qualcomm\Hexagon_SDK\6.7.0.0`.
[`setup.ps1`](setup.ps1) first checks test signing, the certificate, the SDK, the NPU driver, the sources and the
model file, and stops with the reason if one is missing. Then it:

1. creates `D:\fm\venv-x64` and installs [`requirements-hexagon.txt`](requirements-hexagon.txt);
2. builds the FastRPC transport and FlagMega's native runtime into `D:\fm\out`;
3. builds llama.cpp with the ggml-flagos backend into `D:\fm\ggml-flagos\build\bin`;
4. compiles the model: 15 subparts x 3 programs, linked into `libqwen4_35b_ggml.so` and signed into
   `D:\fm\out\stage`.

The first run took 59 minutes, almost all of it step 4. If it stops halfway, run `.\setup.ps1` again: finished work
is kept. After a change to FlagMega's kernels, run `.\setup.ps1 -Force` to compile the model again.

## 4. Run

```powershell
.\run.ps1                                  # complete "The capital of France is"; expect "Paris"
.\run.ps1 -Prompt "Why is the sky blue?" -Tokens 200
.\run.ps1 server                           # OpenAI-compatible server on http://127.0.0.1:8080/v1
.\run.ps1 bench                            # llama-bench: prompts of 512 to 32768 tokens, and generation
```

[`run.ps1`](run.ps1) starts unmodified llama.cpp with the NPU device and keeps the token embedding, the per-layer
embedding, `hc_head` and the output head on the CPU. `-Extra` passes more arguments to llama.cpp, for example
`-Extra '--top-k','40'`.

The per-layer (n-gram) embedding is 13.4 GB, and each token reads only a few of its rows. `run.ps1` leaves it on the
SSD (`-lzm on`), so keep the GGUF file on a fast local SSD. If nothing else needs the memory, `-Extra '-lzm','off'`
(`complete` and `server`) loads it into RAM; [Results](#results) has the difference.

The model thinks before it answers. The server returns that text in `reasoning_content`, and it counts towards
`max_tokens`: with a small limit, `content` comes back empty.

The first answer takes a while: loading the model and packing its weights for the NPU took about 3 minutes here. The
server is ready when `http://127.0.0.1:8080/health` returns `ok`. Run one NPU process at a time.

## Results

Measured on the X2E94100 laptop (48 GB, Windows 11 ARM64, AC power) with `.\run.ps1 bench`: llama.cpp `d264076`,
`-fa 1`, two repetitions, one NPU process.

| Test | Tokens/s |
| --- | ---: |
| pp512 | 872.3 ± 10.0 |
| pp1024 | 994.6 ± 7.2 |
| pp4096 | 992.1 ± 0.2 |
| pp16384 | 954.9 ± 6.4 |
| pp32768 | 913.0 ± 9.4 |
| tg128 | 22.83 ± 0.40 |

llama-bench prompts are random tokens, so almost every one reads new rows of the n-gram embedding from the SSD. Real
text costs less. The same 2243-token English prompt and 200 generated tokens, with identical output:

| n-gram embedding | Prompt, tokens/s | Generation, tokens/s | Load | Least free memory while loading |
| --- | ---: | ---: | ---: | ---: |
| On the SSD (default), two runs | 845, 847 | 22.6, 22.7 | 156 s, 151 s | 13.1 GB, 13.7 GB |
| In RAM (`-lzm off`), one run | 929 | 22.9 | 192 s | 1.8 GB |

- `llama-completion` with "The capital of France is" continues "Paris. The capital of Germany is Berlin. ...";
  with a 2447-token prompt it answers "The capital of France is Paris.".
- `llama-server` answered a chat request at 22.5 tokens/s. Serving, its working set was 25.5 GB and 13.6 GB of the
  48 GB stayed available.
- After an NPU process exits, Windows took more than a minute (less than ten) to return its memory. Start the next
  one only when the memory is free again.
- Model load, including packing the weights for the NPU, takes about 3 minutes.
- Prompt speed rises while a process runs, as more rows of the n-gram embedding are in memory. With `-lzm off` the
  first minutes are slow too: loading leaves about 2 GB free, Windows pages part of the table out, and it comes back
  row by row. The NPU time per call is constant in both cases. After a few minutes `-lzm off` reached 1202 tokens/s
  in pp1024.
- [The check against the CPU](#check-the-npu-against-the-cpu) on all 15 subparts, 2048 tokens of real text (512 in
  decode): median relative error per token 0.004 to 0.056, largest 0.21 (subpart 12, one token, the same in decode
  and in both prefill programs). Repeated runs gave identical bytes for every subpart and program.

## Limitations

- **Sparse attention.** The model's full-attention layers select the top 2048 positions (QSA). Above 2048 tokens
  of context this build attends to all positions instead. Output stays coherent in the long-prompt check above,
  but it is not the computation the model defines, and it has not been compared with a reference at that length.
- Batch size one, text only.
- The compiled library depends on the GGUF file, the context size and the prefill sizes. Rebuild when one changes.

## Troubleshooting

| Symptom | Cause |
| --- | --- |
| `No trusted CN=FlagMega* code-signing certificate` | Step 1 was run as another user, or without administrator rights. |
| The library fails to load on the NPU | Test signing is off (`bcdedit /enum "{current}"`), or the machine was not restarted. |
| `FlagOS:Hexagon:0` is an unknown device | ggml-flagos was built without `-DGGML_FLAGOS_HEXAGON=ON`: run `.\setup.ps1` again. |
| `'vcruntime.h' file not found` | Visual Studio 2022 C++ ARM64 build tools are missing or incomplete. |
| A library built before fails after a Windows or NPU driver update | Open a new PowerShell window: the driver directory changed. |

To change the kernels, add a model or add a chip, see the [Hexagon guide](../../../docs/guides/hexagon.md).

## For developers

### What the scripts run

Both scripts dot-source [`env.ps1`](env.ps1), which finds the Hexagon SDK, the MSVC ARM64 tools and the NPU driver,
and defines the paths (`$OUT`, `$BIN`, `$PY`, `$FM`, `$FLAGOS`, `$LLAMA`, `$CLANG_CL`) and the run-time variables
of ggml-flagos. To run single steps by hand, do the same in a new window:

```powershell
cd D:\fm\FlagMega\examples\04-qwen4-35b-a3b\qualcomm-x2-elite-extreme-q4_k_m
. .\env.ps1 -Root D:\fm
.\build_host.ps1                     # step 2 of setup.ps1
& $PY build.py --force               # step 4; build.py --help lists the options, such as --ctx
```

Step 3 is the CMake build in [`setup.ps1`](setup.ps1), with `-DGGML_FLAGOS_HEXAGON=ON` (it is off by default, and
without it the build succeeds but has no NPU device). `run.ps1` reads the context size from the compiled manifests,
because llama.cpp's `-c` must equal the KV capacity the library was built for (33792 by default).

### Check the NPU against the CPU

Do this after a change to the kernels or the compiler, before measuring speed. A wrong kernel often still gives
fluent text, so a correct answer to a prompt proves little. The check runs one subpart at a time on the NPU and
compares its output, token by token, with llama.cpp on the CPU.

It needs an **ARM64** Python 3.12 (the host library is ARM64, so the x64 Python of `setup.ps1` cannot load it):

```powershell
cd D:\fm\FlagMega\examples\04-qwen4-35b-a3b\qualcomm-x2-elite-extreme-q4_k_m
. .\env.ps1 -Root D:\fm
& "C:\path\to\arm64\python.exe" -m venv "$Root\venv-arm64"
$PYA = "$Root\venv-arm64\Scripts\python.exe"
& $PYA -m pip install numpy pyyaml tqdm
```

Write the CPU reference once. It takes about a minute and 2.6 GB of disk for 2048 tokens of any English text, such
as a long README:

```powershell
.\check\build_dump.ps1
$GGUF = "$OUT\models\Qwen4-35B-A3B-Q4_K_M.gguf"
$REF = "$OUT\ref"; mkdir $REF
$names = "model.input_embed,ple_embd," + (((0..39) | % { "l_last-$_" }) -join ",")
$keep = $env:GGML_BACKEND_PATH; $env:GGML_BACKEND_PATH = ""      # CPU only
& "$BIN\dump_ref.exe" $GGUF TEXT.txt 2048 1024 $REF $names
$env:GGML_BACKEND_PATH = $keep
```

Then check each subpart and program:

```powershell
foreach ($part in 0..14) {
    & $PYA .\check\check_part.py --ref $REF --part $part --program decode --tokens 512 --repeat 1
    & $PYA .\check\check_part.py --ref $REF --part $part --program prefill1024 --tokens 2048
    & $PYA .\check\check_part.py --ref $REF --part $part --program prefill512 --tokens 1024
}
```

Each line reports the relative error per token, `||npu - cpu|| / ||cpu||` over the subpart's output, and whether
repeated runs gave identical bytes. The output looks like:

```
part 14 prefill1024-s14 (layers to 39), 2048 tokens: 424.2 ms on the NPU, repeats identical ['f17830a5', 'f17830a5']
  vs CPU, relative error per token: median 0.0159, p99 0.0567, max 0.106; worst tokens [(1747, 0.106), ...]
```

What to expect is in [Results](#results). A kernel bug usually shows as a maximum far above that on a few tokens,
or as repeats that differ. The script exits with 1 when repeats differ or a value is not finite.

Each run loads the subpart's weights (up to 4 GB) first, so one run takes one to three minutes. It is one NPU
process: do not run llama.cpp at the same time.

## Files

| File | What |
| --- | --- |
| [`setup.ps1`](setup.ps1) | Checks the machine and builds everything (step 3) |
| [`run.ps1`](run.ps1) | Runs the model with llama.cpp (step 4) |
| [`requirements-hexagon.txt`](requirements-hexagon.txt) | Python packages of the compiler |
| [`env.ps1`](env.ps1) | Paths, compiler environment and run-time variables |
| [`build_host.ps1`](build_host.ps1) | Builds the FastRPC transport and FlagMega's native runtime |
| [`build.py`](build.py) | Compiles, links and signs the model library |
| [`sign.py`](sign.py) | Catalog signing |
| [`host/`](host) | Windows ARM64 sources of the FastRPC transport |
| [`check/`](check) | CPU reference dump and the per-subpart check (For developers) |
