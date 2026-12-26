# InferenceDeck

Cross-platform control plane for local AI inference — discover runtimes and GGUF models, detect hardware, estimate fit, manage profiles, benchmark performance, and control local or remote inference endpoints.

## Current scope

InferenceDeck is a clean continuation of the portable core developed in the earlier local **Llama Control Center** project. Historical Windows and Linux control surfaces were used as donor implementations, but machine-specific paths, service files, compiled runtimes, and private endpoint configuration are intentionally excluded.

### Core

- Discover local `llama.cpp`, `vllm.cpp`, MLC LLM, KoboldCpp, Ollama, LM Studio, vLLM, and MLX runtimes.
- Discover GGUF models from configured and common model locations.
- Detect CPU, GPU, system memory, VRAM, and available acceleration backends.
- Estimate model fit and performance, with `llama-fit-params` integration when available.
- Resolve and manage portable model profiles.
- Prepare `llama-server`, `vllm-server` (vllm.cpp), `mlc_llm serve` (MLC LLM) or KoboldCpp launch commands and manage servers started by InferenceDeck.
- Pause/resume tracked servers without losing process state, or release the GPU (stop the server, keep its settings) and restore it later.
- Benchmark local OpenAI-compatible inference endpoints and retain bounded benchmark history.
- Inspect Hugging Face tooling and runtime update availability.
- Generate portable launch scripts without overwriting hand-written scripts.
- Serve one OpenAI- and Anthropic-compatible inference API in front of whichever local or remote target is active (`inferencedeck-gateway`), optionally loading the profile each request names.

### Frontends

- Local browser control panel (`inferencedeck-web`).
- System tray that fronts everything InferenceDeck does (see [System tray](#system-tray)): `inferencedeck-tray` on Windows and macOS, `frontends/linux/` on Linux. No .NET runtime needed.
- All frontends use the same InferenceDeck control API; they do not duplicate model discovery or server-management logic.

### Remote and cloud endpoints

InferenceDeck supports two endpoint lanes, which say who runs the model:

- `remote_host` — a self-hosted runtime on another machine you control, such as `llama.cpp` on a GPU box reached over a LAN or tailnet. An endpoint whose `provider` is `llamacpp` or `ollama` defaults to this lane when `lane` is omitted.
- `true_cloud` — a hosted API such as OpenRouter, where the request leaves your infrastructure.

How requests reach the endpoint is a separate, optional `transport` field: `tailscale`, `lan`, or `https`. Tailscale is a transport, not a provider. When `transport` is omitted, it is inferred from `baseUrl`: `*.ts.net` names and tailnet addresses (`100.64.0.0/10`, `fd7a:115c:a1e0::/48`) count as Tailscale, `true_cloud` endpoints default to HTTPS, and anything else is left unlabelled. Any other `transport` value makes the endpoint invalid. The optional `host` field names the machine; it defaults to the hostname in `baseUrl`. The tray and web UI label each endpoint from these fields, for example `Qwen3-32B (Thanatos · Tailscale · Self-hosted)` or `Claude Sonnet (OpenRouter · Cloud)`.

Endpoint definitions live under the per-user InferenceDeck configuration directory in `remote_endpoints/*.json`. Generic examples are provided in `examples/remote_endpoints/`.

Only one remote/cloud endpoint may be active at a time. When one is active, starting a local profile is refused until the remote endpoint is disabled. API-key **values are never stored in endpoint JSON**; configs contain only an environment-variable name such as `PROVIDER_API_KEY`. `apiKeyEnv` and `model` are required for `true_cloud` endpoints (the model is pinned, so a client's default model name is never billed to your key; pick another model explicitly with `<endpoint>/<model>` through the gateway). `apiKeyEnv` is optional for `remote_host` endpoints, so a self-hosted server that does not check keys, such as `llama-server` without `--api-key`, needs no dummy variable. If a `remote_host` config does name `apiKeyEnv`, that variable must be set before the endpoint can be enabled.

### Web/control authentication

Loopback-only use is authentication-optional. Any non-loopback bind is refused unless authentication is configured.

Environment variables:

- `INFERENCEDECK_USER` — login name, default `admin`.
- `INFERENCEDECK_TOKEN` — shared password/token.
- `INFERENCEDECK_TOKEN_FILE` — file containing the shared password/token.
- `INFERENCEDECK_TRUSTED_PROXIES` — comma-separated IP addresses or CIDR ranges (`10.0.0.0/8`; `localhost` means loopback) of reverse proxies in front of InferenceDeck. Failed logins are throttled per client address (5 per 5 minutes; IPv6 clients per /64), and at most 50 failures from all clients together per 5 minutes, after which clients wait until the window clears, except those that authenticated successfully from their address in the last 24 hours. A success clears an address's failures, but no address gets more than 20 failures per 5 minutes, since several people may share it. Behind a proxy every request comes from the proxy, so list it here and InferenceDeck throttles by the client in `X-Forwarded-For` instead. This applies to the control API and the inference gateway alike. The header is ignored from any other address, so clients can't use it to dodge the throttle. Entries that aren't addresses or ranges (hostnames) are reported at startup and ignored.

Browser login creates an in-memory session and an `HttpOnly; SameSite=Strict` cookie (also `Secure` when served over HTTPS). Programmatic clients and tray frontends may send the same token in `X-Auth-Token`.

Do not bind the web/control service to a LAN or tailnet address without setting a token; InferenceDeck will fail closed rather than expose unauthenticated process controls.

Over plain HTTP the token and session cookie cross the network unencrypted, so a plain-HTTP bind off loopback is refused unless it is a Tailscale address or you pass `--allow-insecure-http`. For a LAN bind, serve HTTPS (a tailnet already encrypts traffic between its devices):

```bash
inferencedeck-web --host 0.0.0.0 --certfile cert.pem --keyfile key.pem
```

The trays verify the certificate, so use one they trust (for example a Tailscale or internal-CA certificate) and point `INFERENCEDECK_URL` at `https://`.

### Deliberately not owned

- Bundled `llama.cpp`/`vllm.cpp` binaries or compiled AVX/CUDA builds.
- `llama.cpp`/`vllm.cpp` source-build management. InferenceDeck consumes runtimes rather than owning their compiler/build toolchains.
- Machine-specific EVECOR paths, systemd units, Windows task definitions, credentials, or private endpoint addresses.

## Install

Prerequisite: [Tailscale](https://tailscale.com/download), installed and signed in on every
machine that should share models. It is how one machine reaches a model running on another,
over an encrypted connection. The tray and web UI say so when it isn't connected. Models on
the same machine work without it.

From a checkout (InferenceDeck is not published on PyPI):

```bash
python -m pip install -e .          # core, CLI and web UI
python -m pip install -e ".[tray]"  # also the Windows/macOS tray (pystray, Pillow)
```

## CLI

```bash
inferencedeck inventory --pretty
inferencedeck profiles --pretty
```

or:

```bash
python -m inferencedeck inventory --pretty
```

Commands (all print JSON; with no command, `inventory` runs):

| Command | What it does |
|---|---|
| `inventory` | Runtimes, GGUF models and profiles. |
| `profiles` | Profiles from `models.json` resolved against discovered models. |
| `resolved-inventory` | Inventory plus resolved profile matches. |
| `prepare MODE` | Build the `llama-server` command for a profile without launching it. |
| `servers` | Servers started by InferenceDeck. |
| `stop --server-id ID` / `stop --mode MODE` | Stop a tracked server. |
| `logs SERVER_ID [--lines N]` | Read a tracked server's log. |
| `config validate [--strict] [--json]` | Check `config.json`, `models.json` and remote endpoint files without starting anything (see below). Exits 1 on errors. |
| `config schema config\|profiles\|endpoint` | Print the JSON Schema for a configuration file. |
| `hf-files REPO` | List the GGUF quants (split shards grouped) and vision projectors in a Hugging Face repo. |
| `pull REPO --quant Q4_K_M` / `pull REPO --pattern GLOB` | Download one quant: every shard, plus the repo's mmproj (`--no-mmproj` to skip). `--dry-run` shows the files first. |
| `colab-benchmark REPO --quant Q4_K_M [--gpu T4]` | Benchmark a model on a Colab GPU through RunnerPool ([below](#benchmarking-on-a-colab-gpu)). |
| `updates [--channel stable\|prerelease] [--refresh]` | Compare each installed runtime's version with its latest upstream release (see below). |

Discovery commands accept `--project-root`, `--model-dir` (repeatable), `--max-files`
and `--no-manifest`.

### Update checks

`inferencedeck updates` compares installed versions with the latest GitHub release
for llama.cpp, Ollama, vLLM, vllm.cpp, MLC LLM, KoboldCpp and MLX. It never downloads or
replaces anything, and caches results for an hour (`--refresh` skips the cache). The
channel defaults to `update_channel` in config.

- **vllm.cpp** is read from the release archive's `VERSION` file, else from
  `vllm-server --version`, else from a running server's `/version`. A `+cuda`-style
  backend suffix is ignored when comparing.
- **MLC LLM** is read from the installed `mlc-llm*` wheel in the Python environment
  that runs `mlc_llm`. Nightly builds (`0.26.dev94`) compare against release tags as
  PEP 440 orders them. A source checkout that still reports `0.1.dev0` has no real
  version, so it isn't checked.
- A project that tags versions without publishing GitHub releases is checked against
  its highest matching tag instead.

The web UI's **Runtime updates** card and both trays' **Runtime updates** menu show
the same results (API: `GET /api/updates` for cached results; `POST /api/updates` with a JSON body skips the cache and asks GitHub again). They check
when they start and then every 30 minutes (web) or hourly (trays); **Check now**
asks GitHub again. Each update links to its GitHub release page.

## Configuration

| Item | Location |
|---|---|
| Settings (`config.json`) | Config dir: `%APPDATA%\inferencedeck` on Windows, `$XDG_CONFIG_HOME/inferencedeck` or `~/.config/inferencedeck` elsewhere. Override with `LCC_CONFIG_DIR`. |
| Remote/cloud endpoints | `remote_endpoints/*.json` in the config dir. |
| Logs, state, generated launch scripts | Cache dir: `%LOCALAPPDATA%\inferencedeck`, `$XDG_CACHE_HOME/inferencedeck` or `~/.cache/inferencedeck`. Override with `LCC_CACHE_DIR` (and `LCC_LAUNCH_SCRIPTS_DIR` for scripts). |
| Profiles (`models.json`) | The project root: `--project-root`, else the nearest parent of the working directory containing `models.json`, `llama-server`, `switch-model.ps1` or `pyproject.toml`. |

`config.json` keys include `model_dirs`, `runtime_dirs`, `llama_server_path`,
`llama_runtime`, `llama_fit_params_path`, `extra_llama_args`, `vllm_cpp_server_path`,
`extra_vllm_cpp_args`, `mlc_llm_path`, `extra_mlc_llm_args`, `koboldcpp_path`,
`extra_koboldcpp_args`, `default_host`, `default_port`, `server_history_limit`,
`idle_release_seconds`, `concurrent_vram_check` and `runnerpool_command` (see `inferencedeck/config.py` for the
full list and defaults). Stopped servers stay listed, with their logs, as history;
`server_history_limit` (default 5) sets how many are kept before the oldest records and
their log files are deleted.

GGUF models are scanned in `model_dirs`, the `LCC_MODEL_DIRS`, `LLAMA_MODELS_DIR` and
`LLAMA_CPP_MODEL_DIRS` path lists, `LLAMA_CPP_HOME/models`, `models/` under the project
root and working directory, common home folders (`~/models`, `~/llms`, …), LM Studio's
model folders and the Hugging Face cache (`HF_HOME`). A whole drive is never scanned.

Runtime discovery also checks for already-running servers at `LLAMA_SERVER_URL` (or
`LLAMA_SERVER_HOST`/`LLAMA_SERVER_PORT`), `OLLAMA_HOST`, `LMSTUDIO_HOST`, `VLLM_HOST`,
`VLLM_CPP_SERVER_URL` and `MLC_LLM_SERVER_URL`. `HF_TOKEN` (or `HUGGINGFACE_TOKEN`) is sent with Hugging Face
metadata requests when set.


### Checking the configuration

`inferencedeck config validate` (or `inferencedeck-web --check-config`) checks the three
files that shape what InferenceDeck does, without launching servers, probing hardware or
opening ports:

- `config.json`: key types and allowed values, unknown keys (a typo such as
  `idel_release_seconds` is otherwise silently ignored), and configured paths that don't
  exist. A `config.json` that isn't valid JSON is an error, since InferenceDeck then runs
  on defaults.
- `models.json`: each profile has a unique `mode`, typed `recommended_params` (for
  example `ctx_size` must be an integer and `flash_attn` a boolean), unknown params with a
  "did you mean" hint, and runtimes that are detected but cannot be launched.
- `remote_endpoints/*.json`: the same rules the endpoint loader enforces, plus unknown
  keys; an `apiKey` stored in the file is an error.

Errors mean a file won't work as written; warnings mean it will, but probably not as
meant. `inferencedeck-web` prints any problems when it starts, the web UI shows them in the
Status card, and `GET /api/config/check` returns them as JSON. `--strict` makes warnings
fail the command too, for CI.

The schemas are also in `schemas/` (`config.schema.json`, `models.schema.json`,
`remote-endpoint.schema.json`). Point an editor at one for completion and inline checks,
e.g. `"$schema": "https://raw.githubusercontent.com/Deep-Sixed/InferenceDeck/main/schemas/models.schema.json"`
in `models.json`.
## Choosing a llama.cpp build

### Editing configuration while InferenceDeck runs

`config.json`, `models.json` and the remote endpoint files are read on use, so edits take
effect without a restart. An edit only takes effect if the file still parses and, for
`config.json`, passes the checks above (a wrong type or value, not just an unknown key).
Otherwise the previous version stays in effect and the rejected one is reported until it
is fixed or reverted. That covers a file caught half-saved by an editor as well as a real
mistake. The web UI shows an "edit not applied" note in the Status card, and
`GET /api/status` lists the file under `config_rejected`.

A file with no previous good version runs on defaults (no profiles, for `models.json`),
as does a deleted file. While `config.json` holds a rejected edit, settings the web UI
would save there (such as the pinned runtime) are refused, so your edit isn't
overwritten.

InferenceDeck picks the llama-server build this CPU can run:

1. A pinned build (`llama_runtime` in config, or the web UI's Runtime menu), if it is compatible.
2. The standard build. Standard builds need AVX2.
3. An AVX1 compatibility build with CUDA, when an NVIDIA GPU is present.
4. A CPU-only AVX1 compatibility build.
5. Otherwise it refuses to start and says why each build was rejected.

So AVX2 machines use the normal llama.cpp build, and AVX-only CPUs (e.g. older
Xeons) fall back to a CUDA AVX1 build. It never launches a build that needs an
instruction set the CPU lacks, even if pinned. `llama-fit-params` and `llama-cli`
are taken from the same build folder as the chosen server.

Builds are found at `llama_server_path` or `LLAMA_SERVER`/`LLAMA_SERVER_BIN` (treated as
pins), under `runtime_dirs`, `LLAMA_CPP_HOME`, the project root and working directory
(including `bin`, `build*/bin` and Visual Studio `Release` folders), and on `PATH`. Each build's requirements come from, in order:

- an `inferencedeck-runtime.json` next to the binary:
  ```json
  {"variant": "cuda-avx1", "label": "CUDA AVX1 build", "cpu": {"requires": ["avx", "f16c"]}, "gpu": {"backend": "cuda"}}
  ```
- the build's `CMakeCache.txt` (`GGML_AVX`, `GGML_AVX2`, `GGML_FMA`, `GGML_F16C`, `GGML_CUDA`);
- otherwise it is assumed to be a standard build that needs AVX2.

## Downloading models from Hugging Face

`inferencedeck pull` (and `POST /api/hf/download`) fetch exactly one quant of a repo.
Split GGUFs (`-00001-of-00003`) are grouped so all shards come down together, and a
vision projector (`mmproj`, preferring F16) is added when the repo has one. No match,
or more than one, fails with the list of available quants instead of guessing.

```bash
inferencedeck hf-files unsloth/gemma-3-4b-it-GGUF --pretty
inferencedeck pull unsloth/gemma-3-4b-it-GGUF --quant Q4_K_M
inferencedeck pull unsloth/gemma-3-4b-it-GGUF --pattern '*UD-Q4_K_XL*' --dest ~/models
```

Files go to the Hugging Face cache (already scanned for models) unless `--dest` is
given; the control API always uses the cache. The download runs the `hf` CLI
(`huggingface-cli` on older installs, from `pip install huggingface_hub`), which
resumes interrupted downloads and uses `HF_TOKEN` for gated repos.

## Benchmarking on a Colab GPU

For a model this machine's GPU can't hold, `inferencedeck colab-benchmark` runs the usual
benchmark on a Google Colab GPU. It needs
[RunnerPool](https://github.com/Deep-Sixed/RunnerPool) set up for Colab, which requests the
GPU, limits its time, releases it and counts the compute units. Tell InferenceDeck how to run
RunnerPool in `config.json`:

```json
{ "runnerpool_command": ["sudo", "-n", "runnerpoold"] }
```

RunnerPool can be elsewhere, as long as the command passes standard input through and doesn't ask
for a password: `["ssh", "root@HOST", "runnerpoold"]`, or from Windows
`["wsl.exe", "-d", "DISTRO", "-u", "root", "--exec", "/usr/local/sbin/runnerpoold"]`.

```bash
inferencedeck colab-benchmark Qwen/Qwen3-32B-GGUF --quant Q4_K_M --gpu A100 --max-minutes 20 --pretty
```

- **It costs compute units**, so it only runs when you ask. The quant and its fit on the GPU are
  checked first; `--force` skips the fit check.
- This copy of InferenceDeck is what runs there, with llama.cpp from conda-forge. It times three
  short prompts and one long one; the reported speed is the middle short run.
- Results join the benchmark history as `MODEL (Colab GPU)`. They are left out of this machine's
  telemetry and of fleet placement.
- Only public repos: `HF_TOKEN` is never sent to Colab.
- Colab may have no GPU of the type you ask for. The command then fails without costing anything.

This measures a model; it does not serve one. A Colab machine can't be used as a remote endpoint.

## Multi-GPU, LoRA and other launch options

Profile `recommended_params` map to `llama-server` flags:

| Param | Flag | Example |
|---|---|---|
| `split_mode` | `--split-mode` | `"layer"`, `"row"`, `"tensor"`, `"none"` |
| `tensor_split` | `--tensor-split` | `[3, 1]` or `"3,1"` |
| `main_gpu` | `--main-gpu` | `0` |
| `rpc_servers` | `--rpc` | `["10.0.0.2:50052"]` |
| `lora` | `--lora` / `--lora-scaled` | `["style.gguf", {"path": "domain.gguf", "scale": 0.5}]` |
| `override_kv` | `--override-kv` (one per entry) | `["tokenizer.ggml.add_bos_token=bool:false"]` |
| `rope_scaling`, `rope_scale`, `rope_freq_base`, `rope_freq_scale` | `--rope-*` | `"yarn"`, `4` |
| `yarn_orig_ctx`, `yarn_ext_factor`, `yarn_attn_factor`, `yarn_beta_slow`, `yarn_beta_fast` | `--yarn-*` | `32768` |
| `numa` | `--numa` | `true` (distribute), `"isolate"`, `"numactl"` |
| `mmap`, `mlock` | `--load-mode`, or `--no-mmap`/`--mlock` on older builds | `false`, `true` |
| `load_mode` | `--load-mode` (translated for older builds) | `"mmap+mlock"`, `"dio"` |

llama.cpp renames flags between releases, so InferenceDeck reads each `llama-server`'s
`--help` once (cached until the binary changes) and spells renamed flags the way that
build expects: `--load-mode` versus `--no-mmap`/`--mlock`, and `--spec-draft-n-max`/`-n-min`
versus `--draft-max`/`--draft-min` for the `draft_max`/`draft_min` keys. A flag the build
doesn't list is reported as a warning before launch.

Invalid values are left out of the command and reported as warnings. These params pick
hardware and files, so they live in the profile and can't be changed over the control
API. The fit test passes the split to `llama-fit-params` and applies the `-ts`/`-sm`/`-mg`
it suggests.

The memory-fit estimate and Smart Tune size a split across every GPU it uses: all
discrete GPUs on the primary GPU's backend by default (llama.cpp's own default), only
`main_gpu` with `split_mode: "none"`, the listed ones with `device: "CUDA0,CUDA1"`, and
with `tensor_split` the card that fills first bounds the total. Each GPU is charged its
own runtime overhead and keeps its own headroom.

## Running a profile on vllm.cpp

[vllm.cpp](https://github.com/mudler/vllm.cpp) is a standalone C++ engine (no Python)
with vLLM's serving core: continuous batching, a paged KV cache and prefix caching.
It loads the same GGUF files as llama.cpp, plus Safetensors. It is a second backend
alongside llama.cpp, not a replacement, and it is still alpha: its CLI can change
between releases.

A profile runs on vllm.cpp when its `recommended_params` set `"runtime": "vllm.cpp"`.
The runtime is part of the profile and can't be switched over the control API.

```json
{"mode": "qwen-vllm", "name": "Qwen3 8B (vllm.cpp)",
 "recommended_params": {"runtime": "vllm.cpp", "ctx_size": 32768, "max_num_seqs": 8}}
```

`vllm-server` is found at `vllm_cpp_server_path` in config, `VLLM_CPP_SERVER` /
`VLLM_CPP_SERVER_BIN`, under `VLLM_CPP_HOME` or `runtime_dirs` (`bin/` of a release
archive or `build/examples/` of a source build), or on `PATH`. Discovery also probes a
running vllm.cpp server at `VLLM_CPP_SERVER_URL` (default `http://127.0.0.1:8000`, the
same port vLLM's probe uses).

| Profile param | `vllm-server` flag |
|---|---|
| `ctx_size` | `--max-model-len`, and `--num-blocks` sized to hold one sequence that long |
| `num_blocks` / `kv_cache_memory_mib` / `block_size` | `--num-blocks` / `--kv-cache-memory` / `--block-size` |
| `max_num_seqs`, `max_num_batched_tokens` | `--max-num-seqs`, `--max-num-batched-tokens` |
| `kv_cache_dtype` | `--kv-cache-dtype` (e.g. `fp8`) |
| `reasoning` | `--enable-thinking` / `--no-enable-thinking` (unset: the chat template decides) |
| `enable_prefix_caching` | `--enable-prefix-caching` / `--no-enable-prefix-caching` |
| `speculative_config` | `--speculative-config` (JSON) |
| `tool_call_parser`, `reasoning_parser`, `scheduling_policy`, `generation_config`, `tokenizer_config`, `mmproj` | the flag of the same name |

llama.cpp-only settings (`gpu_layers`, `threads`, `cache_type_k`, …) and sampling
values (vllm-server takes those per request) produce a warning rather than a flag.
Start, Stop, Pause, Release GPU, Restart, the Context presets and Benchmark work the
same as for llama.cpp; Start waits up to 180 s for readiness. Generated launch scripts
call `vllm-server --model …` for these profiles. Fit needs `llama-fit-params` and
stays llama.cpp-only.

## Running a profile on MLC LLM

[MLC LLM](https://github.com/mlc-ai/mlc-llm) compiles models ahead of time with Apache
TVM and serves them on CUDA, Metal, Vulkan, ROCm or OpenCL. It does **not** load GGUF:
it serves MLC weight folders (those with an `mlc-chat-config.json`, such as the
`mlc-ai/*-MLC` repos on Hugging Face). So an MLC profile names its model with
`mlc_model` instead of being matched against discovered GGUF files:

```json
{"mode": "qwen-mlc", "name": "Qwen3 8B (MLC LLM)",
 "recommended_params": {"runtime": "mlc-llm", "mlc_model": "HF://mlc-ai/Qwen3-8B-q4f16_1-MLC",
                        "ctx_size": 16384, "mlc_mode": "server"}}
```

`mlc_model` is a local MLC folder or an `HF://org/repo` id, which `mlc_llm serve`
downloads into its own cache on first start. InferenceDeck runs the `mlc_llm` command
from `mlc_llm_path` in config, `MLC_LLM_BIN` or `PATH`, or `python -m mlc_llm` when
the `mlc-llm` package is installed in InferenceDeck's own Python environment. Discovery
also probes a running MLC server at `MLC_LLM_SERVER_URL` (default `http://127.0.0.1:8000`).

| Profile param | `mlc_llm serve` argument |
|---|---|
| `mlc_model` | the model (positional) |
| `mlc_mode` | `--mode` (`local`, `interactive` or `server`) |
| `device` | `--device` (e.g. `cuda:0`, `metal`, `vulkan`; default `auto`) |
| `model_lib` | `--model-lib` (otherwise MLC JIT-compiles one) |
| `enable_prefix_caching` | `--prefix-cache-mode radix` / `disable` |
| `ctx_size`, `max_num_seqs`, `max_total_seq_length`, `prefill_chunk_size`, `gpu_memory_utilization`, `tensor_parallel_shards`, `sliding_window_size` | `--overrides` (`context_window_size`, `max_num_sequence`, … ) |

As with vllm.cpp, llama.cpp-only settings and sampling values produce a warning.
Start waits up to 600 s, since the first start may download weights and compile a
model library. Generated launch scripts call `mlc_llm serve $model …`; Fit stays
llama.cpp-only.

## Running a profile on KoboldCpp

[KoboldCpp](https://github.com/LostRuins/koboldcpp) is a llama.cpp fork shipped as a
single executable. It loads the same GGUF files, so a KoboldCpp profile is matched
against discovered models exactly like a llama.cpp one; set `"runtime": "koboldcpp"`:

```json
{"mode": "qwen-kobold", "name": "Qwen3 8B (KoboldCpp)",
 "recommended_params": {"runtime": "koboldcpp", "ctx_size": 16384}}
```

InferenceDeck runs the executable from `koboldcpp_path` in config, `KOBOLDCPP_BIN`,
`KOBOLDCPP_HOME` or `runtime_dirs` (the release names `koboldcpp`,
`koboldcpp-linux-x64`, `koboldcpp-mac-arm64`, `koboldcpp.exe`, `koboldcpp_nocuda.exe`,
… are all recognized) or `PATH`, or `koboldcpp.py` under Python for a source checkout.
It always passes `--skiplauncher`, so the Tk launcher never opens.

KoboldCpp picks its own GPU backend (CUDA, Vulkan or CPU, with no-AVX2 and failsafe
modes for older CPUs), thread counts and GPU layers (autofit) when a profile leaves them
unset, so a profile needs nothing beyond `runtime` (its context defaults to 16K). llama.cpp-style
settings map to KoboldCpp's flags:

| Profile param | KoboldCpp flag |
|---|---|
| `ctx_size`, `threads`, `threads_batch` | `--contextsize`, `--threads`, `--blasthreads` |
| `gpu_layers` | `--gpulayers` (`auto` or unset: KoboldCpp's autofit) |
| `acceleration_backend` `cuda`/`rocm`/`vulkan`/`cpu`, `device` | `--usecuda`/`--usevulkan`/`--usecpu`, with the device's GPU index |
| `batch_size` | `--batchsize`, rounded down to one KoboldCpp accepts (16-4096, powers of two) |
| `cache_type_k`/`cache_type_v` | `--quantkv` (one type for both: f16, bf16, q8_0, q5_1, q4_0) |
| `flash_attn: false`, `kv_offload: false`, `mmap: true` | `--noflashattention`, `--lowvram`, `--usemmap` |
| `jinja`, `reasoning` | `--jinja_tools`, `--jinjathink true/false` |
| `draft_model`, `draft_max` | `--draftmodel`, `--draftamount` |
| `tensor_overrides`, `mmproj`, `n_predict` | `--overridetensors`, `--mmproj`, `--defaultgenamt` |

Settings KoboldCpp has no flag for (`ubatch_size`, `cache_reuse`, …) and sampling values
produce a warning. Start waits up to 120 s, since one-file builds unpack themselves
before loading. Generated launch scripts call it with `--model $model …`; update checks
use `LostRuins/koboldcpp` releases; Fit stays llama.cpp-only.

## Local control API and web UI

```bash
inferencedeck-web --host 127.0.0.1 --port 8716
```

This one process serves the web UI and the control API (`/api/*`) and is the only
process that changes tracked server state. The Windows and Linux trays talk to it
at `INFERENCEDECK_URL` (default `http://127.0.0.1:8716`).

### System tray

The tray is the front end for everything below. Its menu is defined once
(`inferencedeck/tray_menu.py`) and drawn natively on Windows, macOS and Linux, so every
platform has the same items:

| Menu | What it does |
|---|---|
| **Model** | Every model on this machine, with its size. Picking one switches to it: the loaded model is released once its gateway requests finish. |
| **Start** *(last model)* | Starts the model that last loaded successfully, at the context size it had. |
| **Start alongside** | Starts a model next to the running one, optionally with a sampling preset. If the usual port is taken and the profile doesn't set its own `port`, the next free one is used. |
| **Remote & cloud models** | Uses a model on another machine or a cloud API instead of a local one. |
| Server controls, **Other servers** | The controls in the next table, for every running or released server. |
| **Open chat UI**, **Live logs**, **Open log file** | The running server's chat page and its log. |
| **Performance** | Benchmark, GPU fit check and recent results. |
| **llama.cpp runtime** | Which llama.cpp build to use. |
| **Machines** | What each fleet machine is running, and which one suits a model (needs `fleet_peers`). |
| **Gateway** | Starts the OpenAI/Anthropic-compatible gateway. |
| **Download models…** | Opens the web UI's Hugging Face download page. |
| **Runtime updates**, **System**, **Open config file** | Updates, hardware and Tailscale state, and `config.json`. |

A model file needs no profile: any GGUF of 100 MB or more that no profile runs is offered
with default settings (8K context, all layers on the GPU). Give it a profile in
`models.json` to change them.

When a model doesn't fit in GPU memory, a **⚠** item appears at the top of the menu with the
choices: release the other model, use one of your other machines, or start anyway.

### Running big models on another machine

A machine whose GPU can't hold a model can use one running elsewhere on your tailnet. On
the machine with the bigger GPU, serve the model on its Tailscale address with
`llama-server`, or with LM Studio's server (turn on serving to the network). Then add an endpoint file on each
smaller machine, in `remote_endpoints/` under the config folder:

```json
{"displayName": "Gemma 12B", "provider": "openai", "lane": "remote_host", "host": "Big PC",
 "transport": "tailscale", "baseUrl": "http://big-pc.your-tailnet.ts.net:1234/v1", "model": "gemma-12b"}
```

It then appears under **Remote & cloud models**, and is offered when a model is too big for
the local GPU. Any machine that joins the tailnet can be used this way, including a
temporary one such as a hosted notebook, while it is running. Give the server an API key (`apiKeyEnv`) if
others share your tailnet.

### Server controls

The same in the web UI and the tray:

| Control | What it does |
|---|---|
| **Pause / Resume** | Freezes the server process. The model stays loaded, so VRAM is **not** freed. |
| **Release GPU / Restore** | Stops the server (freeing VRAM) and keeps its profile and settings; Restore starts it again. |
| **Reload & restart** | Stops and starts the server with the same settings. |
| **Context 8K–128K** | Restarts the server (or restores a released one) at that context size. |
| **Stop** | Stops the server. On a released server it forgets the saved settings. |

Starts run one at a time. Start is refused when the profile already has a running server
(unless the caller asks to stop it first) or when another tracked server is using the same
port.

### Idle auto-release

InferenceDeck can release a server's GPU (the same as **Release GPU**) once it has
gone a set time without requests; **Restore** starts it again with the same settings.
It is off by default. Set a default for all servers with `idle_release_seconds` in the
app config, or per server with **Auto-release** in the web UI or tray (`POST
/api/idle` with `server_id` and `seconds`, or `null` to use the default). A profile
param or launch override named `idle_release_seconds` sets it at start.

InferenceDeck is not in the request path, so `inferencedeck-web` polls each server's
llama-server `/slots` every 15 seconds. A slot that is processing, or one that took a
new task since the last poll, counts as activity. A server whose `/slots` cannot be
read (started with `--no-slots` or `--api-key`, not responding, or a vllm.cpp server,
which has no `/slots`) is never auto-released. The idle clock restarts when `inferencedeck-web` restarts.
Requests through the gateway also count (see [Requests in flight](#requests-in-flight)): a server with a
gateway request running is never released, even before any slot starts processing it.

### Model capabilities

Profiles (`GET /api/profiles`) and tracked servers carry a `capabilities` object:
`input` (`text`, `image`, `audio`), `output` (`text`, `embedding` or `score`), `tools`,
`embedding`, `reranker` and `context_max` (the context the model was trained for), with
`sources` saying where each came from. Filter profiles with
`GET /api/profiles?capability=tools` (or `image`, `audio`, `embedding`, `reranker`).

- **GGUF header** (read once and cached, never while listing): a tool-calling chat
  template, the trained context length, and the pooling type, which marks embedding
  and reranking models. Until a model has been started or fitted once, the profile list
  shows these as unknown.
- **The launch:** image/audio input only when a projector is passed. Set
  `"vision": true` on the profile (or as a launch override) to pass the `mmproj-*.gguf`
  found next to the model as `--mmproj`, or name one with `"mmproj"`. The web UI notes
  when a projector is found but not enabled. The projector's size is included in the GPU
  memory check. `"reranking": true` adds `--reranking` for reranker models (`"embedding":
  true` already adds `--embedding`).
- **The profile:** a `capabilities` object in the profile's params overrides any
  field, e.g. `{"capabilities": {"tools": false, "context_max": 32768}}`.
- **The running server:** once llama-server is ready, what its `/props` reports
  (modalities, tool support, per-request context) replaces the guesses.

Generated launch scripts now use the same launch params as Start, so they also pick up the
profile's sampling preset and projector.

### Live logs

Each tracked server has a **Logs** button in the web UI that opens a live view of its
log. Behind it is `GET /api/logs/stream?server_id=…` (server-sent events; add
`&stream=stderr` or `stdout` for one file, `&history=` bytes of backlog, default 64 KiB).
It sends recent history, then new lines as llama-server writes them.

Servers write straight to their log files under the cache dir, so the files stay the
complete record and a slow browser can never stall a server. The stream is what's
bounded: history is capped, a viewer that falls more than 1 MiB behind skips ahead
(and is told how much it missed), at most 8 streams run at once, and the web view
keeps the last 2000 lines. A stream ends when its server is no longer tracked; a
restart gives the server a new id, so reopen **Logs** after one. `GET /api/logs` (the
last N lines) now reads only the end of the file instead of loading all of it.

### Starting a server next to running ones

Before a llama.cpp server starts (Start, Restore, Reload & restart, Benchmark), InferenceDeck
checks that it fits in GPU memory next to the servers already running. It estimates the new
server's VRAM with the same estimator as the fit badges, and compares it with:

- **free VRAM right now**, from `nvidia-smi` (or available memory on Apple silicon), which
  already counts running servers; or, when that isn't available,
- **total VRAM minus the estimates of the tracked servers that are running** (paused ones
  included, since they keep their VRAM; released ones are not counted).

If the model would fit on its own but not alongside what is running, the start is refused
(HTTP 409, `"reason": "vram_conflict"`) with a `vram_plan` naming the fewest servers to
release, biggest first. The web UI then offers to release them and continue (Restore brings
them back) or to start anyway. Over the API, send `"release_conflicts": true` or
`"force": true` with `/api/start`, `/api/restore` or `/api/restart`. `POST /api/plan` with a
`mode` reports the plan without starting anything.

A server answering gateway requests is never picked for release. If only releasing such a
server would make room, the start is refused (HTTP 409, `"reason": "vram_busy"`) even with
`release_conflicts`; try again once its requests finish, or send `"force": true`.

A tight fit, or a model too big for the GPU even alone, starts with a warning as before;
the Fit tools are the place to shrink it. Set `concurrent_vram_check` in the app config to
`"warn"` to never refuse, or `"off"` to skip the check. Only the primary GPU is checked, and
vllm.cpp launches are not checked.

### Request defaults and sampling presets

A profile can set what requests get when they don't choose for themselves:

```json
{
  "sampling_preset": "coding",
  "temperature": 0.3,
  "n_predict": 2048,
  "jinja": true,
  "chat_template_kwargs": {"enable_thinking": false}
}
```

- `sampling_preset` is one of `coding`, `factual`, `balanced` or `creative`
  (`GET /api/sampling` lists their values). A profile's own values sit on top of
  its preset, so the example above is the coding preset with `temperature` 0.3.
- A preset picked at launch (the web UI's preset menu next to **Start**, or
  `"overrides": {"sampling_preset": "creative"}` on `POST /api/start`) replaces the
  profile's sampling values; other explicit overrides still win over it. `"none"`
  drops the profile's preset.
- `chat_template_kwargs` becomes llama-server's `--chat-template-kwargs`, for switches
  such as `enable_thinking` or `reasoning_effort`. It is read by the Jinja chat
  template, so pair it with `"jinja": true`. It can only be set in the profile, not
  over the API.

These become llama-server launch flags, so they are **defaults**: a request that sends
its own `temperature`, `max_tokens` or `chat_template_kwargs` still gets what it asked
for. The web UI shows each running server's defaults. Forcing a value over the
client's (llama-swap's `setParams`) would need InferenceDeck in the request path, which
it is not. vllm.cpp servers take sampling per request only, so presets there only
produce the usual "not applied" warning.

### Remote access

Off loopback, InferenceDeck requires authentication **and** an encrypted transport,
because the login password, token and session cookie would otherwise cross the network
in the clear. Authentication alone doesn't protect them.

```bash
export INFERENCEDECK_USER=admin
export INFERENCEDECK_TOKEN='use-a-secret-from-your-secret-manager'

# Over Tailscale: bind to this machine's Tailscale address (WireGuard encrypts it).
inferencedeck-web --host 100.x.y.z --port 8716

# Over a LAN: serve HTTPS (session cookies are then marked Secure).
inferencedeck-web --host 192.168.1.20 --port 8716 --certfile cert.pem --keyfile key.pem
```

Don't use `--host 0.0.0.0` for "the tailnet": it listens on every interface, including
the ordinary LAN. A plain-HTTP non-loopback bind is refused unless you pass
`--allow-insecure-http`, or put InferenceDeck behind an HTTPS reverse proxy and keep it
on loopback.

The token above is illustrative; don't commit it to the repository or a config file.

### Telemetry

The control process collects telemetry locally and never sends it anywhere. Two
endpoints serve it, behind the same authentication as the rest of the API:

| Endpoint | Format | Contents |
|---|---|---|
| `GET /api/telemetry` | JSON | System CPU, load and memory; live NVIDIA GPU utilisation, VRAM, temperature, power and clock; per-server state, uptime, startup time, context size, resident memory, CPU time and GPU memory; per-server requests and tokens (see below); the latest benchmark per profile; lifecycle counters and the most recent lifecycle events |
| `GET /metrics` | Prometheus text | The same readings as `inferencedeck_*` metrics, one series per profile |

Lifecycle events are `server.started`, `server.ready`, `server.start_failed`,
`server.stopped`, `server.stop_failed`, `server.suspended`, `server.resumed`,
`server.released`, `server.restored` and `benchmark.completed`. Their counters live in memory and reset
when the control process restarts, as Prometheus counters do. Readings are cached
for two seconds so a UI poll and a scrape share one `nvidia-smi` call. GPU readings
need `nvidia-smi`, and per-process memory and CPU time need Linux `/proc`. On other
platforms those fields are left out. They are never reported as zero.

#### Requests and tokens

InferenceDeck doesn't sit between clients and the inference server, so it reads
request and token counts from the server itself. llama-server is launched with
`--metrics` (set `"metrics": false` in a profile to turn this off), and each live
server's `/metrics` counters are read with a one-second timeout. Paused servers
are skipped. The readings for each server are:

| Field | Meaning |
|---|---|
| `requests_active`, `requests_deferred` | Requests being processed, and waiting for a free slot |
| `prompt_tokens_total`, `tokens_generated_total` | Token counters since the server started |
| `tokens_per_second` | Generation speed, over the time the server spent generating since the previous reading. Absent while idle, never zero |
| `prompt_tokens_per_second` | Prompt-processing speed, measured the same way |
| `throughput_tokens_per_second` | Tokens generated per wall-clock second since the previous reading (zero while idle) |
| `kv_cache_usage_percent` | Share of the KV cache in use, on llama.cpp builds that report it |

Rates are worked out from how InferenceDeck's own readings of the counters change,
so another scraper doesn't change them. llama-server resets its
`llamacpp:prompt_tokens_seconds` and `llamacpp:predicted_tokens_seconds` gauges on
every scrape, though, so a separate Prometheus job scraping llama-server directly
sees those two gauges cover shorter windows. The counters it scrapes are unaffected.
vllm.cpp servers are read the same way if they serve vLLM-style `vllm:*` metrics.

#### History and graphs

`inferencedeck-web` also samples the snapshot every 5 seconds and keeps it for the
**Telemetry** card in the web UI. That card has one chart per measure: GPU
utilisation, VRAM, temperature, power and clock; GPU memory, generation speed,
prompt-processing speed, active requests and KV cache per server; CPU and RAM. Hovering one chart moves a crosshair across all of them. Lifecycle events
are marked on the charts, with failed starts and stops in red. A data table
under the charts lists the latest, average and peak value of every series.

The last hour is kept at full resolution in memory. One-minute averages are
written to one JSON-lines file per UTC day under the cache directory's
`telemetry/` folder, so the 6h, 24h and 7d views survive a restart. Lifecycle
events go into the same files. Gaps in a chart mean the control process wasn't
running. The same data is available as `GET /api/telemetry/history?range=15m|1h|6h|24h|7d`.

| Setting (`config.json`) | Default | Meaning |
|---|---|---|
| `telemetry_sample_seconds` | `5` | Seconds between samples; `0` turns history off |
| `telemetry_retention_days` | `7` | Days of one-minute averages kept on disk |

#### Prometheus

Scrape `/metrics` with Prometheus (the token goes in a bearer header, which Prometheus sends natively):

```yaml
scrape_configs:
  - job_name: inferencedeck
    static_configs:
      - targets: ["127.0.0.1:8716"]
    authorization:
      credentials_file: /etc/prometheus/inferencedeck-token   # omit when auth is off
```

#### OpenTelemetry

`inferencedeck-web` can also push telemetry to an OpenTelemetry Collector, or any
OTLP/HTTP receiver. It is off unless an endpoint is set, and it is the only
telemetry that leaves the machine. It speaks OTLP over HTTP with JSON encoding
(the collector's `otlp` receiver on port 4318), with no extra dependencies.

| Signal | What is sent |
|---|---|
| Metrics | The same readings as `/metrics`, every `otlp_export_seconds`. Gauges stay gauges and counters become cumulative sums |
| Logs | One record per lifecycle event. Failed starts and stops are `WARN` |
| Traces | An `inferencedeck.server.startup` span from launch until ready (or until it gave up, with error status), and an `inferencedeck.benchmark` span per benchmark run |

Turn it on with `otlp_endpoint` in `config.json`, or the standard environment variables:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export OTEL_EXPORTER_OTLP_HEADERS='Authorization=Bearer%20...'   # credentials belong here, not in config.json
export OTEL_SERVICE_NAME=thanatos                                # default: inferencedeck
export OTEL_RESOURCE_ATTRIBUTES=deployment.environment=home
inferencedeck-web
```

| Setting (`config.json`) | Default | Meaning |
|---|---|---|
| `otlp_endpoint` | `""` | OTLP/HTTP base URL; `/v1/metrics`, `/v1/logs` and `/v1/traces` are appended |
| `otlp_export_seconds` | `15` | Seconds between exports |

A collector that is down doesn't affect InferenceDeck. Events are queued (up to
2,000) and retried, and a missed metrics round is replaced by the next one.
`GET /api/telemetry` reports the exporter's state under `otlp`: last export time,
last error, and counts exported and dropped.

#### Machines (fleet view)

With InferenceDeck running on several machines, one web UI can show them all.
List the other machines as peers in `config.json`:

```json
{
  "fleet_name": "thanatos",
  "fleet_peers": [
    {"name": "friday", "url": "https://friday.tail1234.ts.net:8716", "tokenEnv": "FRIDAY_DECK_TOKEN"},
    {"name": "p70", "url": "http://192.168.1.70:8716", "tokenEnv": "P70_DECK_TOKEN", "caFile": "~/p70-ca.pem"}
  ]
}
```

A **Machines** card then appears in the web UI. It has one row per machine with
GPU load, VRAM, the models loaded (with their live tok/s), active requests, and
whether the machine answered. `GET /api/fleet` returns the same data.

- Each peer's `/api/telemetry` is read with its own token, sent as `Authorization: Bearer`.
  The token comes from the environment variable named by `tokenEnv`, never from
  `config.json`. A peer bound to the LAN or tailnet requires a token.
- Peers are asked in parallel with a 3-second timeout, and the combined view is
  cached for 5 seconds. A slow or offline machine shows as unreachable (with the
  reason, such as `HTTP 401 (check its token)`) rather than stalling the page.
- Redirects are refused, so a token is never sent anywhere except the configured URL.
  `caFile` trusts a private CA for a peer served over HTTPS with `--certfile`.
- Only `/api/telemetry` is read, never a peer's own fleet view, so machines that
  list each other don't loop.
- Machine names must be unique across the fleet, this machine's `fleet_name` (or, without
  one, its hostname) included. A peer whose name repeats another is skipped and listed
  under `config_errors` in `/api/fleet`.

**Where should this run?** The card's form, and
`GET /api/fleet/placement?profile=qwen3-30b` (or `?model=<file>.gguf`), rank the
machines for a model:

1. machines with it **loaded** and serving;
2. machines with it loaded but **paused**;
3. machines that have **run it before** (a stopped or released server, or a benchmark);
4. the rest.

Within each group, faster machines rank first (live tok/s, else the last benchmark),
then less busy ones, then those with more free VRAM. Profiles are matched by name,
or by model file name when profile names differ between machines. This is advice
only: nothing is started or routed automatically.

## Inference gateway (API mapping)

```bash
inferencedeck-gateway --host 127.0.0.1 --port 8717
```

The gateway gives applications one stable inference API, whatever is serving the model. The app keeps the same URL whether the model is on this machine, on another box over Tailscale, or on OpenRouter.

### Routing by model name

The gateway picks a target from the `model` name in each request. It can route to:

- every running (not paused) local server;
- every self-hosted (`remote_host`) endpoint;
- cloud endpoints that opt in with `"routable": true`. Cloud endpoints are left out by default, so no request leaves your machines unless you allow it.

A self-hosted endpoint can opt out with `"routable": false`. A cloud endpoint whose API key is not set is left out.

Names are matched without regard to case:

| Target | Names that route to it |
|---|---|
| Remote endpoint | its `aliases`, its `model`, and its file name (`thanatos.json` → `thanatos`) |
| Local server | its profile name, its server id, and its model file name without `.gguf` |

To use any model on a particular endpoint, write `<endpoint>/<model>`. For example, `openrouter/meta-llama/llama-3.3-70b-instruct` sends `meta-llama/llama-3.3-70b-instruct` to the endpoint in `openrouter.json`.

A request with no model name, or one that matches nothing, goes to the **default target**:

1. the enabled remote/cloud endpoint, if there is one;
2. otherwise the first running local server.

This means clients with a hard-coded model name keep working. An enabled endpoint that cannot be used (for example, its key is missing) returns an error rather than silently sending the request somewhere else.

`GET /v1/models` lists every target the gateway can route to, with its aliases, and marks the default. Replies report the model name the client asked for.

```json
{ "provider": "llamacpp", "lane": "remote_host", "host": "Thanatos",
  "baseUrl": "http://thanatos:8080", "model": "qwen3-32b", "aliases": ["big-qwen"] }
```

| Client API | Path |
|---|---|
| OpenAI Chat Completions | `POST /v1/chat/completions` |
| Anthropic Messages | `POST /v1/messages` |
| Model list (every routable name, plus loadable profiles when switching is on) | `GET /v1/models` |
| Health check (no token needed) | `GET /healthz` |

Requests are translated through one internal request format, so each API and each engine needs only one adapter. That means N + M adapters rather than one per API/engine pair.

The translation covers:

- messages and system prompts
- images
- tool definitions, tool calls and tool results
- sampling (`temperature`, `top_p`, `top_k`, `min_p`, penalties, seed, stop sequences)
- streaming, finish reasons and token usage
- errors, returned in the caller's own format

For example, an Anthropic SDK can talk to a local `llama.cpp` server. Engine-specific OpenAI fields (such as `repeat_penalty`) are passed through unchanged.

There are three engine adapters:

- **OpenAI-compatible**, for `llama.cpp`, `vllm.cpp`, vLLM, LM Studio and OpenRouter.
- **Native Ollama** (`/api/chat`), used for endpoints with `"provider": "ollama"`. Its `baseUrl` is the server root, e.g. `http://thanatos:11434`; a URL ending in `/v1` or `/api` also works.
  - Sampling settings become Ollama `options`, with `max_tokens` sent as `num_predict`.
  - Other engine fields go into `options` (e.g. `num_ctx`, `repeat_penalty`), except `keep_alive` and `think`, which go at the top level. OpenAI-only fields such as `parallel_tool_calls` are dropped.
  - `response_format` becomes Ollama's `format` (JSON mode or a JSON schema).
  - Images must be inline (base64); image URLs are refused with a 400.
  - Ollama has no `tool_choice`. `none` is honoured by not offering the tools; a forced or required choice is left to the model.
- **Anthropic Messages API** (`/v1/messages`), used for endpoints with `"provider": "anthropic"`. Its `baseUrl` is the API root, `https://api.anthropic.com`; a URL ending in `/v1` or `/v1/messages` also works. The key from `apiKeyEnv` is sent as `x-api-key`. See `examples/remote_endpoints/anthropic.example.json`.
  - System messages are combined into the top-level `system` prompt.
  - Tool results become `tool_result` blocks, and results for parallel calls share one user turn. Tool-call ids are rewritten to the characters the API allows.
  - `max_tokens` is required by the API. When the client leaves it out, the gateway sends 16000, or 64000 for a streamed request.
  - Only `temperature`, `top_p`, `top_k` and stop sequences are forwarded, because the API rejects unknown fields. `min_p`, penalties, `seed` and engine-specific fields are dropped. Newer Claude models also reject `temperature`/`top_p`/`top_k`; that error reaches the client unchanged.
  - A JSON-schema `response_format` becomes `output_config.format`. JSON mode without a schema has no equivalent and is ignored.
  - `required` becomes `tool_choice` `any`, and a named tool becomes `tool`. Some newer models reject forced tool use; that error also reaches the client unchanged.
  - Thinking blocks in replies are not passed on. Prompt caching counts toward the reported input tokens. A 529 (overloaded) reaches the client as a 503.

The Anthropic API's `thinking` setting is dropped, and its server tools (such as `web_search`) are rejected.

API keys for remote endpoints are attached by the gateway from `apiKeyEnv`. A client's own key is never forwarded upstream.

### Choosing between machines that serve the same model

Two targets can answer to the same name, for example a local `qwen3-30b` and the
`friday` endpoint aliased `qwen3-30b`. When `fleet_peers` is configured (see
**Machines** above), the gateway orders them by the fleet's placement ranking:

1. machines with the model **loaded** and serving, fastest first (live tok/s, else
   the last benchmark), then least busy;
2. machines that answer but don't have it loaded;
3. machines the fleet view can't see (for example, no peer entry for that endpoint's host);
4. machines where it is loaded but **paused**, which can't answer until resumed.

A remote endpoint is matched to a fleet machine by the host name in its `baseUrl`,
its `host` label, or its file name. Local servers belong to this machine.

This only reorders targets that already match the name. It never starts, stops or
switches a model, and it never makes a request wait: the gateway reads the fleet
view it last cached and refreshes it in the background. Until the first view
arrives, and whenever telemetry is unavailable, targets keep their usual order.
Without `fleet_peers`, or with `"gateway_placement": false`, routing is exactly as
described above.

Every reply carries `X-InferenceDeck-Target: <model> @ <endpoint|local>`.
`GET /route?model=qwen3-30b` shows the target a name would route to and the
ranking behind it, without loading anything. With model switching on, a name that
would load a profile reports `"action": "switch"` with `would_load` and
`would_release`, and a target marked `"loaded": false`; otherwise `"action": "route"`.
### Requests in flight

The gateway counts the requests it is sending to each local server, from the moment the
request is routed until the last byte of the reply (streamed or not) has been sent. Each
gateway process keeps its counts in `<cache>/inflight/gateway-<pid>.json`; `inferencedeck-web`
reads them, ignoring (and deleting) the files of gateways that are no longer running.

- **Idle auto-release** treats a server with requests in flight as busy, and each finished
  request restarts its idle clock.
- **Model switching** (`--switch-models`) waits for them before releasing a server, and
  gives up with a 503 rather than stop one mid-request.
- **Making room** for another model (`release_conflicts`) never releases a server with
  requests in flight; the start is refused with `"reason": "vram_busy"` instead. The check
  runs again just before releasing, so a request that arrived after the plan was made still
  holds the server.
- **Status**: `/api/status` adds `in_flight` and `last_request_at` to each server the gateway
  has sent requests to, and the web UI shows "N in flight".

Only requests through the gateway are counted. Requests sent straight to a server's own
port are still seen by idle release through `/slots`, but not by the making-room check.
Stop, Release GPU and Reload & restart are explicit and act immediately. Two Start requests
for the same profile were already serialised: the second one is refused while the first
server is tracked.

### Switching models on demand

```bash
inferencedeck-gateway --switch-models   # or "gateway_model_switching": true in config.json
```

With switching on, a request can also name a launchable profile that isn't running, by
its mode, display name or `alias`, and the gateway loads it, as Ollama does. Names that
already route somewhere (a running server, a routable endpoint) are used as they are,
without switching. A client can move between local models just by changing `model`:

1. every other running local server is released (stopped; its settings are kept, so
   Restore in the web UI or tray brings it back);
2. the named profile is resumed if paused, restored if released, or started;
3. the request is answered once the server reports ready.

Only one model is loaded at a time, since profiles usually share the GPU and the
default port. The switch itself runs in `inferencedeck-web` (`POST /api/switch`), so it
is safe with several gateway processes on one machine:

- Switches are serialized machine-wide: concurrent requests for the same model, from
  any gateway, load it once.
- Before releasing a server, it waits up to two minutes for requests *any* gateway
  process is still answering from it, including streams (see
  [Requests in flight](#requests-in-flight)), and checks again just before each release.
- If requests are still running when the wait runs out, nothing is stopped: the request
  that asked for the switch gets a 503 ("still serving …, try again shortly"). Stopping a
  busy server is only ever an explicit Release.
- The profile is checked first (it exists, its model and runtime are found), so asking for
  one that can't launch stops nothing. If the start itself fails, the servers the switch
  released are restored.

It can't see clients that talk to `llama-server` directly.

The gateway does not start processes itself. Like the trays, it asks the
`inferencedeck-web` control API at `INFERENCEDECK_URL` (default
`http://127.0.0.1:8716`, with `INFERENCEDECK_TOKEN` when set), so that process remains
the only owner of server state. If the control API can't be reached, a switch fails
with a 503 that says so. A model name that matches no profile is not an error: it goes
to the default target as before. While a remote endpoint is enabled, local models are
not loaded (local starts are refused then); requests that name one go to the default
target. `GET /v1/models` adds each loadable profile with `"loaded": false`.

The gateway uses the same bind rule as the control API: loopback only, unless a token is set (`INFERENCEDECK_TOKEN` or `INFERENCEDECK_TOKEN_FILE`). With a token set, clients send it as their API key (`Authorization: Bearer …` or `x-api-key`, or `X-Auth-Token`), so standard OpenAI and Anthropic SDKs work unchanged. Failed tokens are throttled per client like web logins (5 per 5 minutes), and `INFERENCEDECK_TRUSTED_PROXIES` applies here too, so behind a reverse proxy each client keeps its own throttle. POST requests must be sent as `Content-Type: application/json`, as the OpenAI and Anthropic SDKs do; anything else gets 415, which stops a web page you visit from quietly using the gateway.

The gateway serves plain HTTP only; it has no `--certfile` option. For use across a LAN, reach it over a tailnet or put it behind a TLS reverse proxy.

## Development

```bash
python -m unittest discover -s tests -v
```

CI exercises Python 3.10 and 3.12 on Linux, Windows, and macOS, including the tray's menu logic. A separate job runs the Linux tray's menu on GTK.

## Provenance

InferenceDeck refracts functionality proven in the earlier Llama Control Center, Thanatos Windows tray, and EVECOR Linux tray/web control experiments into one portable core with multiple thin frontends. The donor environments remain historical/reference material rather than runtime dependencies.
