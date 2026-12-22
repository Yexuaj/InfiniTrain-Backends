# Ascend backend

The backend registers `ascend` in InfiniTrain's `PrivateUse1` slot. It supports
training GPT-2, LLaMA-3, Qwen3 and Mixtral on Ascend 910B with CANN 9.2.0
in FP32 and BF16 autocast.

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
  Mailbox staging allocations also reclaim cached pool blocks and idle staging
  buffers before retrying.
  `GetMemPoolPeakMB` reports peak live and reserved capacity in MiB, excluding
  CANN's internal allocations.
- **Operators.** Training uses elementwise operations, matmul, linear, layer
  normalization, embedding, attention masking and softmax, `new_gelu`,
  cross-entropy, slicing, transpose and tensor operations such as fill, cast,
  views and reductions. Transformer operators include RoPE (Sin, Cos and
  Outer), Rsqrt, SwiGLU, Stack, RepeatInterleave and Sigmoid. Stack supports
  INT64 in both directions. MoE routing uses TopK, Scatter and Equals.
  - Sin and Cos support BF16 natively. `SinBackward` and `CosBackward` evaluate
    derivatives in FP32. Other gradients include `ReciprocalBackward`,
    `PowBackward`, Div, Exp, Log, Min, Max and Gather, with scatter-add for
    repeated Gather indices.
  - BF16 Outer computes in FP32 because CANN 9.2.0 on 910B rejects BF16 in
    `aclnnGer`. `OuterBackward` promotes both vectors and the incoming gradient
    to their widest dtype (BF16 or FP32) and returns two FP32 gradients.
    Use FP32 master parameters for training since leaf gradients must match
    their parameter dtype.
  - `TrilForward`, `TrilBackward`, `TriuForward` and `TriuBackward` support FP32
    and BF16 matrices and batches.
  - `EqualsForward`, `Lt`, `Le`, `Gt`, `Ge`, `And` and `Or` broadcast the right operand
    to the left shape and return numeric zeros and ones in the promoted dtype
    (FP32, BF16 or INT64). `LeScalar` and `GtScalar` preserve the input dtype.
- **Optimizers.** SGD and Adam support training with FP32 master weights
  under BF16 autocast. Adam uses fused ACLNN AdamW with zero weight decay.
- **Distributed training.** `HcclImpl` supports FP32 and BF16 `AllReduce`,
  `Broadcast`, `Reduce`, `AllGather` and `ReduceScatter` in one or multiple processes.
  Differentiable broadcast reduces replica gradients to the source rank.
  Grouped `Broadcast` and `Reduce` submit standalone HCCL calls in communicator
  order after the group closes. This avoids a CANN 9.2.0 broadcast hang and
  corruption of reduction parameters during grouped replay.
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
  -DBUILD_TEST=OFF -DINFINITRAIN_ASCEND_BUILD_SMOKE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-ascend --target ascend_smoke ascend_mnist_smoke \
  ascend_gpt2 ascend_llama3 ascend_qwen3 ascend_mixtral infini_run
```

CMake finds ACL, ACLNN, HCCL and `libhcomm` under `ASCEND_HOME_PATH`.
Override the toolkit with `-DCANN_PATH=/path/to/cann` or set `CC` and `CXX`
before configuring to select a different host compiler.

With `BUILD_TEST=ON`, the build includes the shared PrivateUse1 GTest suites
and enables the standalone smoke targets by default. Build the test targets and
run CTest with one idle physical NPU visible.

```bash
cmake -S . -B build-ascend -DBUILD_TEST=ON
cmake --build build-ascend
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 ctest --test-dir build-ascend --output-on-failure
```

For a minimal backend build, configure with `BUILD_TEST=OFF` and
`INFINITRAIN_BACKENDS_BUILD_EXAMPLES=OFF`. Set
`INFINITRAIN_ASCEND_BUILD_SMOKE=OFF` if reusing a build directory that previously
enabled smoke tests.

## Smoke tests

Run `npu-smi info` before **each** launch and select idle NPUs. CANN 9.2.0
requires physical IDs in ascending order in `ASCEND_RT_VISIBLE_DEVICES`.
The default suite, operator and comparison coverage, Transformer modes and
MNIST smoke test each require one visible NPU. The distributed modes below
require two.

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

The `ascend_mnist_smoke` harness runs a synthetic training step against a CPU
reference. Use the same single-NPU setup for the Transformer modes.

```bash
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 build-ascend/backends/ascend/ascend_mnist_smoke
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 "$smoke" --transformer-rope
```

- Use `--operator-coverage unary` for derivative checks and
  `--operator-coverage outer` for direct gradients and BF16 Outer → Matmul
  autograd. Run `--operator-coverage triangle <op> <dtype>` with
  `TrilForward`, `TrilBackward` or `TriuBackward` and `fp32` or `bf16`.
- Use `--comparison-coverage check` for tensor and scalar comparisons,
  including mixed dtypes, broadcasting, empty tensors and NaNs.
- Use `--transformer-rope`, `--transformer-stack`, `--transformer-repeat`,
  `--transformer-rsqrt`, `--transformer-swiglu`, `--transformer-mask`,
  `--transformer-chunk` and `--transformer-sigmoid` for Transformer operators
  and their training paths.
- Use `--transformer-moe-topk`, `--transformer-moe-scatter` and
  `--transformer-moe-permute` for Mixtral routing.
- Use `--transformer-llama3-fp32`, `--transformer-qwen3-fp32` or
  `--transformer-mixtral-fp32` for single-NPU training checks. Replace
  `-fp32` with `-bf16` to run with BF16 autocast. Append `-one` for a single step.

## Models

The CMake targets `ascend_gpt2`, `ascend_llama3`, `ascend_qwen3` and
`ascend_mixtral` produce `./gpt2`, `./llama3`, `./qwen3` and `./mixtral`
in `build-ascend/`, matching the upstream model runner. Use `--device ascend`
or use `--help` for model and dataset flags.

### Train GPT-2

Set `data` to the directory containing the training tokens and the llm.c
checkpoint. Use `--device ascend` and one worker thread per visible NPU.
These two-step examples run FP32 on one NPU and BF16 with two pipeline stages.

```bash
data=/path/to/data
args=(--device ascend --input_bin "$data/tiny_shakespeare_train.bin"
      --llmc_filepath "$data/gpt2_124M.bin" --batch_size 1 --sequence_length 8
      --total_batch_size 16 --num_iteration 2 --freq_generate_txt 100)
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0 build-ascend/gpt2 "${args[@]}" \
  --nthread_per_process 1 --dtype float32
npu-smi info
ASCEND_RT_VISIBLE_DEVICES=0,1 build-ascend/gpt2 "${args[@]}" \
  --nthread_per_process 2 --pipeline_parallel 2 --virtual_pipeline_parallel 1 --dtype bfloat16
```

## Environment variables

- `INFINI_ASCEND_SERIALIZE_COMM_INIT` defaults to enabled (`1`). Calls to
  `HcclCommInitAll` are serialized within the process. Only `0`, `false` or
  `FALSE` disable serialization.
- `INFINI_ASCEND_SYNC_COLLECTIVES` is unset by default. To synchronize the
  stream after selected operations, use a comma-separated list of `ar`
  (AllReduce), `ag` (AllGather), `rs` (ReduceScatter), `reduce` (Reduce) and
  `pp` (point-to-point). Use `all` to enable synchronization for every operation.

## Known Limitations / Deferred Follow-Ups

- Adam calls `host_step.To(device)` once per parameter tensor. Each call
  performs a synchronous host-to-device copy. Caching the step scalar on the
  device is a performance follow-up after PR #1.
- Embedding requires FP32 weights, matching GPT-2 autocast master weights.
  BF16 and FP16 embedding weights are deferred to Phase 3 model operator coverage.
- The pinned shared transformer suite passes uninitialized token IDs to
  `TransformerModuleTest.Embedding`. On CANN 9.2.0 the resulting
  `GatherV2` device fault can surface at stream synchronization in the next test.
- `ascend_mnist_smoke` uses synthetic data. A full MNIST example still needs
  the upstream `example/mnist/main.cc` and `example/mnist/dataset.cc`.
- Fusing the four derivative operations in `RsqrtBackward` is deferred to
  Phase 3 performance optimization.
- The pinned upstream `Tensor::RepeatInterleave` adjusts negative axes before
  dispatch. Some out-of-range negative axes can be normalized twice. The
  backend's axis rejection smoke test passes the original axis to the dispatcher.
