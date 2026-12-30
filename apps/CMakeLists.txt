add_executable(edge_bench edge_bench.cpp)
target_link_libraries(edge_bench PRIVATE EdgeInfer::runtime)
set_target_properties(edge_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
