# CANN SDK discovery.
# The cache entry allows -DCANN_PATH to override the toolkit set by set_env.sh.
set(_cann_default "$ENV{ASCEND_HOME_PATH}")
if(NOT _cann_default)
  set(_cann_default "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(CANN_PATH "${_cann_default}" CACHE PATH "Path to the Ascend CANN Toolkit")
unset(_cann_default)

# Keep the spelling of SDK symlinks so a switch between them invalidates discovery.
cmake_path(ABSOLUTE_PATH CANN_PATH BASE_DIRECTORY "${CMAKE_SOURCE_DIR}" NORMALIZE
  OUTPUT_VARIABLE _ascend_resolved_cann_path)
if(DEFINED ASCEND_RESOLVED_CANN_PATH AND
   NOT ASCEND_RESOLVED_CANN_PATH STREQUAL _ascend_resolved_cann_path)
  foreach(_ascend_sdk_entry IN ITEMS
      ASCEND_ACL_INCLUDE_DIR ASCEND_ACLNN_INCLUDE_DIR ASCEND_ACL_LIBRARY
      ASCEND_ACLNN_BASE_LIBRARY ASCEND_ACLNN_MATH_LIBRARY ASCEND_ACLNN_NN_LIBRARY
      ASCEND_HCCL_INCLUDE_DIR ASCEND_HCCL_LIBRARY ASCEND_HCOMM_LIBRARY)
    unset(${_ascend_sdk_entry} CACHE)
  endforeach()
endif()
set(ASCEND_RESOLVED_CANN_PATH "${_ascend_resolved_cann_path}" CACHE INTERNAL "Ascend CANN SDK path for discovery")

find_path(ASCEND_ACL_INCLUDE_DIR NAMES acl/acl.h
  HINTS "${_ascend_resolved_cann_path}/include" NO_DEFAULT_PATH REQUIRED)
find_path(ASCEND_ACLNN_INCLUDE_DIR NAMES aclnnop/aclnn_fill_scalar.h
  HINTS "${_ascend_resolved_cann_path}/include" "${_ascend_resolved_cann_path}/opp/include" NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_ACL_LIBRARY NAMES ascendcl
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_ACLNN_BASE_LIBRARY NAMES nnopbase
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_ACLNN_MATH_LIBRARY NAMES opapi_math
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_ACLNN_NN_LIBRARY NAMES opapi_nn
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)
find_path(ASCEND_HCCL_INCLUDE_DIR NAMES hccl/hccl.h
  HINTS "${_ascend_resolved_cann_path}/include" NO_DEFAULT_PATH REQUIRED)
find_library(ASCEND_HCCL_LIBRARY NAMES hccl
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)
# CANN 9.2 exports the HCCL group entry points from libhcomm.
find_library(ASCEND_HCOMM_LIBRARY NAMES hcomm
  HINTS "${_ascend_resolved_cann_path}/lib64" NO_DEFAULT_PATH REQUIRED)

# Backend implementation archive.
add_library(infini_train_backend_ascend STATIC
  src/backend.cc
  src/runtime/ascend_guard_impl.cc
  src/runtime/ascend_memory_pool.cc
  src/runtime/ascend_workspace_arena.cc
  src/ccl/hccl_impl.cc
  src/kernels/tensor_ops.cc
  src/kernels/matmul.cc
  src/kernels/linear.cc
  src/kernels/embedding.cc
  src/kernels/elementwise.cc
  src/kernels/swiglu.cc
  src/kernels/layernorm.cc
  src/kernels/softmax.cc
  src/kernels/cross_entropy.cc
  src/kernels/routing.cc
  src/kernels/optimizer.cc
  src/kernels/slice.cc
  src/kernels/transpose.cc
  src/kernels/mask.cc
)
add_library(InfiniTrain::Backend::Ascend ALIAS infini_train_backend_ascend)

# Consumers include the registration header. CANN and internal headers are
# implementation details of this target.
target_include_directories(infini_train_backend_ascend
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_include_directories(infini_train_backend_ascend SYSTEM PRIVATE
  "${ASCEND_ACL_INCLUDE_DIR}"
  "${ASCEND_ACLNN_INCLUDE_DIR}"
  "${ASCEND_HCCL_INCLUDE_DIR}"
)
target_link_libraries(infini_train_backend_ascend
  PUBLIC
    InfiniTrain::infini_train
  PRIVATE
    ${ASCEND_ACL_LIBRARY}
    ${ASCEND_ACLNN_BASE_LIBRARY}
    ${ASCEND_ACLNN_MATH_LIBRARY}
    ${ASCEND_ACLNN_NN_LIBRARY}
    ${ASCEND_HCCL_LIBRARY}
    ${ASCEND_HCOMM_LIBRARY}
)

# Executable link interface. The upstream helper adds the core and CPU kernel
# archives and uses --whole-archive to retain static guard and kernel registrars.
# Smoke and model executables consume these rules by linking this target.
add_library(infini_train_backend_ascend_executable INTERFACE)
add_library(InfiniTrain::Backend::AscendExecutable ALIAS infini_train_backend_ascend_executable)
link_infini_train_exe(infini_train_backend_ascend_executable
  EXTRA_ARCHIVES infini_train_backend_ascend
)

if(BUILD_TEST)
  if(NOT COMMAND infini_train_add_privateuse1_test_suites)
    message(FATAL_ERROR
      "The selected InfiniTrain revision does not provide PrivateUse1 test suites. "
      "Update INFINITRAIN_SOURCE_DIR or the pinned submodule revision.")
  endif()

  # The target suffix and CTest label identify this provider; execution still
  # uses the backend-neutral PrivateUse1 device and GTest prefix.
  block(SCOPE_FOR VARIABLES)
    # InfiniTrain v0.7.0 resolves common test sources via PROJECT_SOURCE_DIR.
    # Scope that path to InfiniTrain while creating its provider test targets.
    set(PROJECT_SOURCE_DIR "${INFINITRAIN_SOURCE_DIR}")
    infini_train_add_privateuse1_test_suites(
      BACKEND_NAME ${INFINITRAIN_BACKEND}
      DEVICE_INDEX 0
      LINK_LIBRARIES InfiniTrain::Backend::AscendExecutable
      BACKEND_HEADER "infini_train_ascend/backend.h"
      BACKEND_REGISTRAR infini_train::ascend::RegisterBackend
      TEST_TIMEOUT 300
      RUN_SERIAL
    )
  endblock()
endif()

option(INFINITRAIN_ASCEND_BUILD_SMOKE "Build standalone Ascend hardware smoke targets" ${BUILD_TEST})
if(INFINITRAIN_ASCEND_BUILD_SMOKE)
  add_executable(ascend_smoke EXCLUDE_FROM_ALL tests/smoke.cc tests/transformer_smoke.cc)
  target_include_directories(ascend_smoke PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(ascend_smoke PRIVATE InfiniTrain::Backend::AscendExecutable)

  if(EXISTS "${INFINITRAIN_SOURCE_DIR}/example/mnist/net.cc")
    add_executable(ascend_mnist_smoke EXCLUDE_FROM_ALL
      tests/mnist_smoke.cc
      "${INFINITRAIN_SOURCE_DIR}/example/mnist/net.cc"
    )
    target_link_libraries(ascend_mnist_smoke PRIVATE InfiniTrain::Backend::AscendExecutable)
  else()
    message(STATUS "Skipping ascend_mnist_smoke because the upstream MNIST source is missing")
  endif()
endif()

# Model examples reuse upstream sources with the Ascend registration callback.
if(INFINITRAIN_BACKENDS_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
