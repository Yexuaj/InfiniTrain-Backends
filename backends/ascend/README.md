# Ascend backend

The Ascend provider registers `ascend` in InfiniTrain's `PrivateUse1` slot.
It uses CANN for device contexts, streams, events, memory allocation and copies,
FP32, FP16 and BF16 `Fill` and `Cast`. FP32 and BF16 `Matmul` and `Linear`
support forward and backward. `Matmul` requires matching batch dimensions, and
`Linear` supports optional bias. FP32 `Embedding` supports INT64 and INT32
indices for forward lookup and dense weight gradients.
FP32 and BF16 `Add` use the left operand's shape and broadcast the right
operand to it. Backward reduces the right gradient along broadcast axes.
`NoOpForward` and `NoOpBackward` create Tensor views that share the original
storage. Aligned D2D copies can be queued on a Stream. ACLNN calls and transfers
involving ordinary host buffers complete synchronously.

BF16 `Matmul` and `Linear` return BF16 activations and their backward kernels
return FP32 gradients, following InfiniTrain's existing autocast training
convention with FP32 parameters. A BF16 `Linear` with bias adds the bias in
FP32 before converting the final output to BF16.

On 910B with CANN 9.2.0, creating a stream-ordered memory pool returns
`ACL_ERROR_RT_FEATURE_NOT_SUPPORT`. `MallocAsync` uses synchronous allocation
and returns a null pointer for zero bytes. `FreeAsync` waits on the supplied
Stream before freeing a non-null pointer.

`GetMemPoolPeakMB` reports the per-device peak of live bytes allocated through
the backend, rounded down to MiB. With synchronous allocation and no cached
blocks, the used and reserved peaks are equal. This covers Tensor storage and
operator workspaces allocated by the backend. CANN internal memory is outside
this measurement. Resetting the peak starts at the current live allocation size.

## Build and run the single-device smoke test

Use CANN 9.2.0, CMake 3.28 or later, and a C++20 compiler and standard library
with `std::format` support. The backend links `ascendcl`, `nnopbase`,
`opapi_math` and `opapi_nn` from the CANN Toolkit. From the Backends repository root:

```sh
git submodule update --init --recursive
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
cmake -S . -B build-ascend -G Ninja \
  -DINFINITRAIN_BACKEND=ascend -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=OFF \
  -DBUILD_TEST=OFF -DUSE_OMP=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-ascend --target ascend_smoke
npu-smi info
# Set this to an idle physical NPU reported by npu-smi.
ASCEND_RT_VISIBLE_DEVICES=0 timeout 60s build-ascend/backends/ascend/ascend_smoke
```

CMake defaults to `ASCEND_HOME_PATH` after sourcing `set_env.sh`. Use
`-DCANN_PATH=/path/to/cann` to select a different toolkit location, or
`-DCMAKE_CXX_COMPILER=/path/to/g++` to select a newer host compiler.

The smoke test checks registration, empty and nonempty Tensor allocation,
copies and release after queued D2D, memory peak tracking and reset, explicit
Stream creation, priority and destruction, Event-based dependencies between
Streams, Event query and timing, FP32 and BF16 `Matmul`, `Linear`, and `Add`
forward and backward, FP32 `Embedding` with token and position addition,
FP32, FP16 and BF16 `Fill` through the Dispatcher, FP16/BF16 `Cast` round
trips, and a zero-copy `View`. It requires exactly one visible device.
Training requires additional kernels and runtime APIs. Distributed execution
also requires an HCCL implementation of InfiniTrain's `CclImpl`.

## Build and check the GPT-2 example entry point

With the same toolkit and host compiler environment, enable the example target:

```sh
cmake -S . -B build-ascend -DINFINITRAIN_BACKENDS_BUILD_EXAMPLES=ON
cmake --build build-ascend --target ascend_gpt2
build-ascend/ascend_gpt2 --version
```

The example compiles the upstream GPT-2 sources and calls the Ascend backend
registrar before handling command-line flags. The version command checks
startup through the registrar. Training validation requires the remaining
model kernels.
