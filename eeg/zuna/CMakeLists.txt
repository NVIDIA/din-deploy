add_din_shared_library(din_zuna STATIC zuna.cpp)
target_include_directories(din_zuna PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(din_zuna PUBLIC din_common_ort PRIVATE din_common_rng nlohmann_json::nlohmann_json)

add_din_executable(din_zuna_cli main.cpp)
target_link_libraries(din_zuna_cli PRIVATE din_zuna argparse)
