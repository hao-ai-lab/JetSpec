# Reproduce Table 3

This guide runs the Table 3 protocol with public checkpoints using the `b200-pair`
and `gb200-pair` hardware profiles for both models, and `a100-pair` for 8B.
The default arms are AR, DSpark and JetSpec++. JetSpec++ runs J1-R1 (8B) or
J3-R3 (27B) with a four-row floor. DSpark enables optimized draft kernels
for 8B. The 27B arm replays its sealed recipe with those options off.
The README table records the paper's measurements. Release checkpoints and
the current engine can give different numbers. The prompt populations and
analysis are the paper's.

## Run

Install the engine's GPU dependencies, then run from the repository root:

```sh
python bench/jetspec_plus_plus/reproduce_paper_results.py --model qwen3-8b --assets release \
  --host-values /path/to/host-8b.json --devices 0,1 --output-dir /path/to/table3-8b
python bench/jetspec_plus_plus/reproduce_paper_results.py --model qwen3.8-27b --assets release \
  --host-values /path/to/host-27b.json --devices 0,1 --output-dir /path/to/table3-27b
```

On B200 or GB200, the 8B host-file-only example uses the tuned JetSpec++ draft and gives AR native width-one decode, GEMV and PDL. You can also select the B200 profile explicitly:

```sh
python bench/jetspec_plus_plus/reproduce_paper_results.py --model qwen3-8b --arms AR --hardware b200-pair \
  --host-values /path/to/host-8b.json --devices 0,1 --output-dir /path/to/ar-b200
```

Use `--hardware gb200-pair` on GB200.

`--devices` counts from the first card that a scheduler grants through `CUDA_VISIBLE_DEVICES`, as the serving entry does. Without a scheduler, it names the cards as `nvidia-smi` numbers them.

Run the models in separate output directories. The command writes launch plans and tables in JSON and CSV, and prints the table in the paper's column order and rounding. It refuses to overwrite completed reads, so choose a fresh output directory for a new measurement.

## Host file

The host file tells the command where the local files are:

```json
{
  "schema": "jetspec.serve_host_values/1",
  "cuda_arch": "10.0",
  "rendezvous_mode": "host_port",
  "environment": {"JETSPEC_TARGET_MODEL_PATH": "/path/to/Qwen3-8B", "SSD_HF_CACHE": "/path/to/hub", "SSD_DATASET_DIR": "/path/to/datasets"},
  "artifacts": {"jetspecpp_e6_drafter_release": "/path/to/jetspecpp_e6_drafter_release"}
}
```

Map each registration name below to an absolute directory, and name the directory after its registration. The reader finds a recipe's heads bundle by that name. The command downloads nothing, and the prompts are bundled in `bench/jetspec_plus_plus/prompts/`, located by the bench dataloader.

| Arm | Repository | Path | 8B registration | 27B registration |
| --- | --- | --- | --- | --- |
| JetSpec++ | `JetSpec/jetspec-plus-plus-qwen3-8b`, `JetSpec/jetspec-plus-plus-qwen3p8-27b` | root | `jetspecpp_e6_drafter_release` | `qwen3p8_27b_drafter_main6ep_ep6_release` |
| JetSpec++ | same | `adapter/` | `jetspecpp_e6_adapter_release` | `qwen3p8_27b_adapter_p2_97004` |
| JetSpec++ | same | `calibration/` | `jetspecpp_e6_calibration_release` | `qwen3p8_27b_calibration_release` |
| DSpark | `JetSpec/dspark-qwen3-8b-800k`, `JetSpec/dspark-qwen3p8-27b-800k` | root | `blockhead800k_checkpoint` | `dspark_27b_800k_e6_checkpoint` |

`--artifacts-dir` uses the manifest's destination directories in place of the `artifacts` map.

## Options

- `--resolve-only` prints every launch plan on CPU, without weights.
- `--baselines dspark` is the default; AR and JetSpec++ always run.
- `--baselines dspark,dspark-tp2` adds the optional 8B arm `DS-TP2`, outside the paper population. It runs the DSpark recipe with the target tensor-parallel over both cards and the block head on rank 0. Like the DS arm, it runs the reference verify, and it sums the TP partial outputs with the custom all-reduce (`JETSPEC_TP_CUSTOM_ALLREDUCE=1`). The GPUs column shows 2 for this arm.
- `--arms` selects `AR,DS,JetSpec++` directly, and `DS-TP2` on 8B. AR is always included.
- The Qwen3-8B command uses `--hardware` or the host file's `cuda_arch` to select staging and pair the tuned JetSpec++ draft with the AR width-one settings on B200 or GB200. A plan resolved without either source leaves both sets of tuning off.
  To measure both verify cuts on the first 32 GSM8K prompts with CPU affinity disabled,
  use `--verify-cut embedgather --verify-cut glue8b --cpu-pin off --benchmarks gsm8k --offsets 0`.
- `--verify-cut embedgather --verify-cut glue8b` enables the two optional 8B cuts in DSpark and JetSpec++. Each flag can be used alone. DS-TP2 supports `glue8b`; `embedgather` requires a single-rank target. Omit both flags for the default Table 3 run. Use the same flags when resuming or reducing an existing run.
- `--benchmarks gsm8k,math500` selects the benchmarks.
- `--offsets 0` reads one group of 32 prompts per arm. Fewer than four groups print per-group values without pooling.
- `--resume` keeps the groups that already validate and reads the rest. A damaged read with matching launch settings moves to a numbered invalid subdirectory before its rerun.
- `--reduce-only` validates and reduces existing outputs at the same output path. Both modes require the saved hardware profile, CPU affinity mode, and arm settings.

The reader also needs `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca`
in the cache selected by `environment.SSD_HF_CACHE`, as the engine's generic draft slot.
The target is `Qwen/Qwen3-8B` or `Qwen/Qwen3.8-27B`; use the revision pinned in
`jetspec/engines/jetspec_plus_plus/config/model.json`. Download the models before running,
for example with `hf download REPOSITORY --revision REVISION --local-dir DIRECTORY`.

## Protocol

- Each arm reads offsets 0, 32, 64 and 96, at temperature 0, batch size 1, a 2048-token cap and EOS stopping. AR is always included as the speedup denominator.
- Every group must validate before it enters the table. Repeated runs of a group receive the weight of one group.
- Rule A cuts capped repetition loops only in analysis, and it keeps the closing round's complete time.
- Tau includes all retained rounds. Throughput, round, verify, hit and conditional tau omit each request's first decode round. Beyond verify is the mean round time minus the mean device-timer verify time.
- The 8B JetSpec++ arm selects the served `fast-sm80` preset on A100. On sm100 it selects `qwen3-8b-draft-sm100` from `jetspec/engines/jetspec_plus_plus/config/engine-presets.json`, which adds tuned draft settings to the `reference` engine. The 27B arm selects `fast-sm100` with host staging (`JETSPEC_VERIFY_STAGE_HOST=1`).
- DSpark and JetSpec++ both use N=1 device verify. The default and sm100 8B plans use fused device staging. The 27B speculative plans leave fused device staging off.
- On A100, DS, DS-TP2 and JetSpec++ use early pinned-host blob staging with plan reuse and lean planning. DS and JetSpec++ also write proposals directly into the graph input. Width-one AR uses fused device staging.
- For 8B, every arm, including AR, runs the target model's own kernels. The 27B arms replay the upstream sealed recipes.
- Every read validates its resolved verifier and staging settings (`paper/protocol.py`).
- Per-round timing (anatomy lite) is on in every arm.
- On B200, a separate check used the first sealed 8B GSM8K group to compare legacy graphed AR, width-one AR verification, and DSpark. It checked AR output tokens and measured graph replay through acceptance and commit for the device verify paths.
- The verify column shows the mean device time for the target forward pass plus acceptance across steady rounds when device samples are available. Proposal staging precedes the timer. The commit tail, which includes JetSpec++ outcome packing and submission, is reported separately as `target_verify_commit_tail_ms_p50`.
- In a 27B check on A100, enabling the optional DSpark draft kernels changed draft numerics and moved round boundaries. Tokens could then differ at near ties of the target. With the draft kernels off, the DSpark verify path matched the earlier release on the checked prompts.
- Compare tokens of two trees on one compiler cache. Each cache tunes its own Triton kernels, so separate caches can flip near-tie tokens.

## GB200 notes

- Every arm defaults to `--cpu-pin auto`, which pins each rank to CPUs on its GPU's NUMA node, while the paper's Table 3 pinned only the JetSpec++ pair. Unpinned reads of the 8B JetSpec++ arm ran slower.
- All groups of one command share the compiler cache in `<output-dir>/compiler-cache`, so only the first group of each arm compiles.
- On a cold cache, a pinned pair's warmup can exceed the 10-minute NCCL timeout of its first receive. The command then reruns that group once with the warm cache and keeps the failed log as `read.failed.log`.
