# CMakeList.txt : CMake project for tester_element, include source and define
# project specific logic here.
#
cmake_minimum_required(VERSION 3.15)

project ("call_test_inference_static")

set(CMAKE_C_STANDARD 11)

add_compile_definitions(AMD64_BUILD)
set(CMAKE_BUILD_TYPE Debug)



#add_definitions(-DE2AP_V2 -DKPM_V2)

message("CMAKE_BINARY_DIR " ${CMAKE_BINARY_DIR})

#----------------------------------------------------------------------
# Include 
#----------------------------------------------------------------------
include_directories(
  "${CMAKE_CURRENT_BINARY_DIR}"
#  "./src"
)

# test_inference_dummy_c_api lib code
set(test_inference_lib_srcs "./test_inference_dummy_c_api.c")
set(test_inference_lib_hdrs "./test_inference_dummy_c_api.h")

add_library(test_inference_lib ${test_inference_lib_srcs} ${test_inference_lib_hdrs})

target_link_libraries(test_inference_lib
PUBLIC
-ltensorflow
-lm
)

# call_test_inference code
set(call_test_inference_srcs "./call_test_inference.c")

# grpc server code
add_executable(call_test_inference ${call_test_inference_srcs})
target_link_libraries(call_test_inference
-ltensorflow
-lm
test_inference_lib)