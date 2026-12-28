# Included by the patched engine/metal/CMakeLists.txt.
add_library(moe_mac_forecast STATIC
  "${MOE_FORECAST_DIR}/src/Forecast.cpp" "${MOE_FORECAST_DIR}/src/Metal.mm")
target_include_directories(moe_mac_forecast PUBLIC
  "${MOE_FORECAST_DIR}/include" "${MOE_FORECAST_DIR}/strata")
target_compile_options(moe_mac_forecast PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
target_compile_definitions(moe_mac_forecast PRIVATE ACCELERATE_NEW_LAPACK)
target_link_libraries(moe_mac_forecast PUBLIC
  "-framework Accelerate" "-framework Metal" "-framework MetalPerformanceShaders" "-framework Foundation")
target_compile_definitions(strata_metal_kernels PUBLIC MF_STRATA_ADAPTER=1)
target_link_libraries(strata_metal_kernels PUBLIC moe_mac_forecast)

add_executable(forecast_stream_test "${MOE_FORECAST_DIR}/strata/StreamTest.cpp"
  "${MOE_FORECAST_DIR}/src/Replay.cpp")
target_include_directories(forecast_stream_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(forecast_stream_test PRIVATE strata_metal_kernels)
add_test(NAME forecast_stream COMMAND forecast_stream_test
  "${MOE_FORECAST_DIR}/../models/qwen3.8-flash-next-q6_k_xl.seccf2.bin")
