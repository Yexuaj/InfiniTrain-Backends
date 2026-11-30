set(gpt2_dir "${INFINITRAIN_SOURCE_DIR}/example/gpt2")
set(common_dir "${INFINITRAIN_SOURCE_DIR}/example/common")

# Reuse the upstream GPT-2 entry point and its supporting sources.
add_executable(ascend_gpt2
  "${gpt2_dir}/main.cc"
  "${gpt2_dir}/checkpoint_loader.cc"
  "${common_dir}/tiny_shakespeare_dataset.cc"
  "${common_dir}/utils.cc"
  "${common_dir}/tokenizer.cc"
)

# The upstream main() calls this registrar before validating --device.
target_compile_definitions(ascend_gpt2 PRIVATE
  INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER=\"infini_train_ascend/backend.h\"
  INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR=infini_train::ascend::RegisterBackend
)
target_link_libraries(ascend_gpt2 PRIVATE InfiniTrain::Backend::AscendExecutable)
set_target_properties(ascend_gpt2 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
