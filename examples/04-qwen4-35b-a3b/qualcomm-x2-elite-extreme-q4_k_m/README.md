# Qwen4-35B-A3B Q4_K_M on Snapdragon X2 Elite Extreme (Hexagon v81 NPU)

Run `Qwen4-35B-A3B-Q4_K_M.gguf` with unmodified llama.cpp on Windows on Arm. All 40 decoder layers run on the
Hexagon NPU, for prefill and for decode, in a library that FlagMega compiles. llama.cpp loads that library
through the `ggml-flagos` backend.

```
llama-server / llama-completion / llama-bench   unmodified llama.cpp
  ├─ ggml-cpu.dll        token embedding, per-layer embedding (PLE), hc_head, output
  └─ ggml-flagos.dll     device FlagOS:Hexagon:0, 40 layers
       ├─ flagmega_rt.dll, flagmega_hexagon_host.dll     prefill planner, FastRPC transport
       └─ libqwen4_35b_ggml.so                           compiled by FlagMega, runs on the NPU
            15 subparts x 3 programs: decode (1 token), prefill 1024, prefill 512
```

llama.cpp owns the weights and the KV cache. The compiled library holds code only, so the GGUF file is needed at
run time too.

The same scripts run two more models:

| `-Model` | File in `out\models` | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `qwen4-35b-a3b` (default) | `Qwen4-35B-A3B-Q4_K_M.gguf` | 37,308,182,816 | `e460b427a02773d2efb8f7c267460763333991ef46fb7e6db632894f7a2da3e7` |
| `minicpm5-15b-a2.5b` | `MiniCPM5-15B-A2.5B-Q4_K_M.gguf` | 9,115,883,936 | `658e7b698a9ad0a7bd061b9a676a48c5c6acc0cf8bb98e327d6b3c8b306cf523` |
| `minicpm-v-4.7-35b-a3b` (text only) | `MiniCPM-V-4_7-35B-A3B-Q4_K_M.gguf` | 21,166,255,008 | `9ecf91e814d7e9adc64325b1b65f8628a9b1bb8da4f61a92869ca7489bfd888e` |

The steps below are written for Qwen4. For another model, put its file in place and give `-Model` to `setup.ps1`,
`run.ps1` and `env.ps1`.

## Requirements

Checked on this machine; other configurations are untested.

| | |
| --- | --- |
| SoC | Snapdragon X2 Elite Extreme X2E94100 (Hexagon v81, 8 MiB VTCM) |
| Memory | 48 GB. The model does not fit the NPU's memory limit on a 32 GB machine with these settings. |
| Free disk | 35 GB for the GGUF file and about 5 GB during the build |
| OS | Windows 11 ARM64, with the Hexagon NPU driver (`qcnspmcdm*` in the driver store) |

Install:

- [Hexagon SDK](https://www.qualcomm.com/developer/software/hexagon-npu-sdk) 6.7.0.0 with Hexagon Tools 21.0.04
- Visual Studio 2022 Build Tools with the C++ ARM64 tools
- Windows SDK and WDK 10.0.26100 (for `signtool.exe` and `Inf2Cat.exe`)
- LLVM (`clang-cl`; 22.1.8 was used), CMake, Ninja, Git
- **x64** Python 3.10 or 3.11. The compiler needs `ortools`, which has no Windows ARM64 wheel; x64 Python runs
  under emulation. Nothing at run time uses Python.

All commands below are for Windows PowerShell. `D:\fm` stands for any directory on an NVMe drive.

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
git clone -b x2ee https://github.com/kevinzs2048/FlagMega.git
git clone -b x2ee https://github.com/kevinzs2048/ggml-flagos.git
git clone https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp checkout d264076
mkdir out\models
```

This work is on the `x2ee` branches of these two forks until it is merged into `flagos-ai`.
llama.cpp changes its backend interface often; `d264076` is the revision this was checked with. The NPU device comes
from the `hexagon` provider of ggml-flagos; `setup.ps1` stops if your clone does not have it.

Put `Qwen4-35B-A3B-Q4_K_M.gguf` (34.7 GiB) into `D:\fm\out\models`, or pass `-Gguf <path>` to both scripts below.
The compiled library fits the tensor types of one file, the one in the table above.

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
   `D:\fm\out\qwen4-35b-a3b\stage`.

The first run took 59 minutes, almost all of it step 4 (MiniCPM-V: 27 minutes). If it stops halfway, run `.\setup.ps1` again: finished work
is kept.

To update, run `git pull` in `FlagMega` and `ggml-flagos`, then `.\setup.ps1 -Force`. Without `-Force` the library that
is already there stays in use. Do the same after changing FlagMega's kernels.

## 4. Run

```powershell
.\run.ps1                                  # complete "The capital of France is"; expect "Paris"
.\run.ps1 -Prompt "Why is the sky blue?" -Tokens 200
.\run.ps1 server                           # OpenAI-compatible server on http://127.0.0.1:8080/v1
.\run.ps1 bench                            # llama-bench: prompts of 512 to 32768 tokens, and generation
```

Loading takes about 3 minutes; the server is ready when `http://127.0.0.1:8080/health` returns `ok`. Run one NPU
process at a time. After one exits, Windows can take several minutes to return its memory: wait before the next.

[`run.ps1`](run.ps1) passes `-Extra` on to llama.cpp:

| Option | Effect |
| --- | --- |
| `-Extra '--ctx-checkpoints','0'` (`server`) | A 41-token chat prompt takes 0.38 s instead of 0.94 s. Later turns may have to process the whole history again. |

The server returns the model's reasoning in `reasoning_content`. It counts towards `max_tokens`: with a small limit,
`content` is empty.

## Results

llama-bench with the settings of `.\run.ps1 bench` on the machine above, on AC power, two repetitions:

| Test | Tokens/s | llama.cpp |
| --- | ---: | ---: |
| pp512 | 907 | 660 |
| pp1024 | 1040 | 874 |
| pp4096 | 1035 | 874 |
| pp16384 * | 971 | |
| pp32768 * | 930 | |
| tg128 | 29.9 | 20.9 |
| 1024 + 128 | 216 | 156 |
| 4096 + 256 | 336 | 250 |

llama.cpp is b13548 with its own Hexagon backend (`-dev HTP0`) and its default `-lzm`, which is faster for it than
`-lzm on`. `1024 + 128` is measured as one run: 1024 prompt tokens, then 128 generated.

\* Measured on an earlier build.

llama-server with a 2243-token English prompt and 200 generated tokens:

| Context checkpoints | Prompt, first run | Prompt, later runs | Generation |
| --- | ---: | ---: | ---: |
| On (default) | 848 tokens/s | 960, 961 tokens/s | 30 tokens/s |
| Off (`--ctx-checkpoints 0`) | 910 tokens/s | 1053, 1058 tokens/s | 30 tokens/s |

- The 13.4 GB n-gram (per-layer) embedding stays on the SSD and its rows are read on demand. Loading it into RAM
  (`-lzm off`) gave the same text at the same speed, and left 0.2 GB of memory free while loading.
- How a prompt is cut into chunks changes the rounding, so checkpoints on and off can give different text.
  Against llama.cpp on the CPU, at 48 places in English, Chinese and Python text, the most likely next token was the
  same at 48 for prefill and 46 for decode; the mean KL divergence was 0.013 and 0.009.
- [NPU against CPU](#check-the-npu-against-the-cpu), all 15 subparts: median relative error per token 0.004 to 0.056,
  largest 0.21 (one token in subpart 12). Repeated runs gave identical bytes. Measured on an earlier build.

### MiniCPM

The same settings, two repetitions, against the Hexagon backend of llama.cpp b13548 (`-dev HTP0`) on the same machine,
in tokens/s. `1024 + 128` is measured as one run: 1024 prompt tokens, then 128 generated.

| Test | MiniCPM5-15B-A2.5B | llama.cpp | MiniCPM-V-4.7-35B-A3B | llama.cpp |
| --- | ---: | ---: | ---: | ---: |
| pp512 | 1863 | 795 | 1468 | 819 |
| pp1024 | 2083 | 993 | 1769 | 1190 |
| pp4096 | 1801 | 919 | 1726 | 1158 |
| tg128 | 59.2 | 43.8 | 42.6 | 42.5 |
| 1024 + 128 | 430 | 281 | 314 | 294 |
| 4096 + 256 | 613 | 396 | 499 | 440 |

Most likely next token equal to llama.cpp's on the CPU, at 48 places in English, Chinese and Python text, and the mean
KL divergence:

| | MiniCPM5-15B-A2.5B | MiniCPM-V-4.7-35B-A3B |
| --- | ---: | ---: |
| This backend, prefill | 42, 0.048 | 45, 0.020 |
| This backend, decode | 46, 0.012 | 47, 0.004 |
| llama.cpp's Hexagon backend | 40, 0.130 | 42, 0.079 |

## Limitations

- Full-attention layers should attend to the top 2048 positions only (QSA). Above 2048 tokens this build attends to
  all of them. Output stays coherent, but it has not been compared with a reference.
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
& $PY build.py --gguf $MODEL_GGUF --force   # step 4; build.py --help lists the options, such as --ctx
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
$REF = "$OUT\ref"; mkdir $REF
$names = "model.input_embed,ple_embd," + (((0..39) | % { "l_last-$_" }) -join ",")
$keep = $env:GGML_BACKEND_PATH; $env:GGML_BACKEND_PATH = ""      # CPU only
& "$BIN\dump_ref.exe" $MODEL_GGUF TEXT.txt 2048 1024 $REF $names
$env:GGML_BACKEND_PATH = $keep
```

Then check each subpart and program:

```powershell
foreach ($part in 0..14) {
    & $PYA .\check\check_part.py --gguf $MODEL_GGUF --ref $REF --part $part --program decode --tokens 512 --repeat 1
    & $PYA .\check\check_part.py --gguf $MODEL_GGUF --ref $REF --part $part --program prefill1024 --tokens 2048
    & $PYA .\check\check_part.py --gguf $MODEL_GGUF --ref $REF --part $part --program prefill512 --tokens 1024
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

This does not cover what connects the subparts. `check_text.py` runs the whole model on three texts of at least 1100
tokens each, with prompt lengths that do not fill a chunk, and compares the next token with the CPU:

```powershell
& $PYA .\check\check_text.py --bin $BIN --model $Model --gguf $MODEL_GGUF en.txt zh.txt code.txt
```

Each run of `check_part.py` loads the subpart's weights (up to 4 GB) first, so one run takes one to three minutes. It is one NPU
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
| [`check/`](check) | CPU reference dump, the per-subpart check and the whole-model check (For developers) |
