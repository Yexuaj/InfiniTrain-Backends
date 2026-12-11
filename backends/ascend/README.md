# Ascend backend

The backend registers `ascend` in InfiniTrain's `PrivateUse1` slot. It supports
GPT-2 training on Ascend 910B with CANN 9.2.0 in FP32 and BF16 autocast.

## Runtime and training

- **Runtime.** Device guards select the ACL context for each ACLNN call and
  restore the caller's device. Streams and events order execution. Each stream
  has a workspace arena that holds a lease through launch submission. Aligned
  device copies run asynchronously. Unaligned views and ordinary host transfers
  use a synchronous copy after the stream drains.
- **Memory.** A host-side pool caches device blocks per NPU and uses events
  to order reuse across streams. The smallest fitting block is eligible up to
  `max(4 KiB, 2 * requested bytes)`. Larger blocks stay available for later
  requests. New allocations try huge pages first, then normal pages. On OOM
  the pool synchronizes the device, frees cached blocks and retries once.
  `GetMemPoolPeakMB` reports peak live and reserved capacity in MiB, excluding
  CANN's internal allocations.
- **Operators.** The GPT-2 training path covers elementwise operations, matmul,
  linear, layer normalization, embedding, attention masking and softmax,
  `new_gelu`, cross-entropy, slicing, transpose and tensor operations such as
  fill, cast, views and reductions. Optimizers include SGD and Adam. Adam
  uses the fused ACLNN AdamW kernel with zero weight decay. BF16 autocast
  keeps FP32 master weights.
- **Distributed training.** `HcclImpl` supports FP32 and BF16 `AllReduce`,
  `Broadcast`, `AllGather` and `ReduceScatter` in one or multiple processes.
  In one process, standalone `Send`/`Recv` and grouped `BatchSendRecv` share
  `LocalP2PMailbox`. Use grouped calls when both peers receive first.
  Separate processes use native HCCL point-to-point communication. GPT-2
  supports data (DP), tensor (TP), sequence (SP), pipeline (PP) and virtual
  pipeline (VPP) parallelism.

## Build

Use CMake 3.28 or newer, Ninja, and a C++20 compiler and standard library
with `std::format` support. OpenMP is enabled by default. If unavailable, add
`-DUSE_OMP=OFF` when configuring. Run these commands in Bash from the repository root.

```bash
git submodule update --init --recursive
source /usr/local/Ascend/cann-9.2.0/set_env.sh
cmake -S . -B build-ascend -G Ninja \
  -DINFINITRAIN_BACKEND=ascend -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON \
  -DBUILD_TEST=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-ascend --target ascend_smoke ascend_gpt2 infini_run
```

CMake finds ACL, ACLNN, HCCL and `libhcomm` under `ASCEND_HOME_PATH`.
Override the toolkit with `-DCANN_PATH=/path/to/cann` or set `CC` and `CXX`
before configuring to select a different host compiler.

## Smoke tests

Run `npu-smi info` before **each** launch and select idle NPUs. CANN 9.2.0
requires physical IDs in ascending order in `ASCEND_RT_VISIBLE_DEVICES`.
The default suite requires exactly one visible NPU. The other modes require two.

```bash
smoke=build-ascend/backends/ascend/ascend_smoke
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 "$smoke"          # runtime, pool, kernels and optimizers
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 "$smoke" --ccl # collectives and cross-device dispatch
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 "$smoke" --p2p # standalone and grouped transfers
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 "$smoke" --tp  # tensor and sequence parallelism
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 build-ascend/infini_run --nproc_per_node=2 \
  "$smoke" --ccl-multiprocess
```

## Train GPT-2

Set `data` to the directory containing the training tokens and the llm.c
checkpoint. Use `--device ascend` and one worker thread per visible NPU.
These two-step examples run FP32 on one NPU and BF16 with two pipeline stages.

```bash
data=/path/to/data
args=(--device ascend --input_bin "$data/tiny_shakespeare_train.bin"
      --llmc_filepath "$data/gpt2_124M.bin" --batch_size 1 --sequence_length 8
      --total_batch_size 16 --num_iteration 2 --freq_generate_txt 100)
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 build-ascend/ascend_gpt2 "${args[@]}" \
  --nthread_per_process 1 --dtype float32
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 build-ascend/ascend_gpt2 "${args[@]}" \
  --nthread_per_process 2 --pipeline_parallel 2 --virtual_pipeline_parallel 1 --dtype bfloat16
```

## Environment variables

- `INFINI_ASCEND_SERIALIZE_COMM_INIT` defaults to enabled (`1`). Calls to
  `HcclCommInitAll` are serialized within the process. Only `0`, `false` or
  `FALSE` disable serialization.
- `INFINI_ASCEND_SYNC_COLLECTIVES` is unset by default. To synchronize the
  stream after selected operations, use a comma-separated list of `ar`
  (AllReduce), `ag` (AllGather), `rs` (ReduceScatter) and `pp` (point-to-point),
  for example `ar,rs`. Use `all` alone to enable all four.

## Known Limitations / Deferred Follow-Ups

- Adam calls `host_step.To(device)` once per parameter tensor. Each call
  performs a synchronous host-to-device copy. Caching the step scalar on the
  device is a performance follow-up after PR #1.
- Embedding requires FP32 weights, matching GPT-2 autocast master weights.
  BF16 and FP16 embedding weights are deferred to Phase 3 model operator coverage.
