cmake_minimum_required(VERSION 3.14)
project(sta_backward)

set(OP_NAME timing_diff)

# �� Python 导入用的模块前缀名（必须是 timer_cpp）
# set(CPP_MODULE_NAME timer_cpp)
set(CUDA_MODULE_NAME sta_back_cuda)

set(INCLUDE_DIRS 
  ${CMAKE_CURRENT_SOURCE_DIR}/..
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)

set(LINK_LIBS 
  utility_cxx
  OpenMP::OpenMP_CXX
)

# 构建 timer_cpp（CPU 版本）
# add_pytorch_extension(${CPP_MODULE_NAME} 
#   src/timer.cpp
#   EXTRA_INCLUDE_DIRS ${INCLUDE_DIRS}
#   EXTRA_LINK_LIBRARIES ${LINK_LIBS}
# )

# install(TARGETS 
#   ${CPP_MODULE_NAME} 
#   DESTINATION dreamplacefpga/ops/${OP_NAME}
# )


# 构建 timer_cuda（CUDA 版本）
if (TORCH_ENABLE_CUDA)
  add_pytorch_extension(${CUDA_MODULE_NAME} 
    src/sta_back_cuda.cpp
    src/sta_back_cuda_kernel.cu
    EXTRA_INCLUDE_DIRS ${INCLUDE_DIRS}
    EXTRA_LINK_LIBRARIES ${LINK_LIBS}
  )

  install(TARGETS 
    ${CUDA_MODULE_NAME} 
    DESTINATION dreamplacefpga/ops/${OP_NAME}
  )
endif()

# 安装 Python 源码（timing.py, timing_graph.py）
file(GLOB INSTALL_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.py)
install(FILES ${INSTALL_SRCS} DESTINATION dreamplacefpga/ops/${OP_NAME})
