function(add_ascend_model_example model_name)
  set(target_name "ascend_${model_name}")
  set(model_dir "${INFINITRAIN_SOURCE_DIR}/example/${model_name}")
  set(common_dir "${INFINITRAIN_SOURCE_DIR}/example/common")

  set(model_sources
    "${model_dir}/main.cc"
    "${model_dir}/checkpoint_loader.cc"
    "${common_dir}/tiny_shakespeare_dataset.cc"
    "${common_dir}/utils.cc"
  )
  if(NOT "${model_name}" STREQUAL "mixtral")
    list(APPEND model_sources "${common_dir}/tokenizer.cc")
  endif()
  add_executable(${target_name} ${model_sources})

  # The upstream main() calls this registrar before validating --device.
  target_compile_definitions(${target_name} PRIVATE
    INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_HEADER=\"infini_train_ascend/backend.h\"
    INFINITRAIN_EXAMPLE_EXTERNAL_BACKEND_REGISTRAR=infini_train::ascend::RegisterBackend
  )
  target_link_libraries(${target_name} PRIVATE InfiniTrain::Backend::AscendExecutable)
  set_target_properties(${target_name} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endfunction()

add_ascend_model_example(gpt2)
add_ascend_model_example(llama3)
add_ascend_model_example(qwen3)
add_ascend_model_example(mixtral)

add_executable(ascend_mnist
  mnist.cc
  "${INFINITRAIN_SOURCE_DIR}/example/mnist/net.cc"
)
target_link_libraries(ascend_mnist PRIVATE InfiniTrain::Backend::AscendExecutable)
set_target_properties(ascend_mnist PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
