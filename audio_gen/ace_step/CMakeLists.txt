add_din_shared_library(din_ace_step STATIC ace_step.cpp)
target_include_directories(din_ace_step PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(din_ace_step PUBLIC din_common_ort din_common_io PRIVATE din_common_rng nlohmann_json::nlohmann_json)

add_din_executable(din_ace_step_cli main.cpp)
target_link_libraries(din_ace_step_cli PRIVATE din_ace_step argparse)
