cmake_minimum_required(VERSION 3.16)
project(cluster_dashboard LANGUAGES CXX)
add_executable(cluster-dashboard server.cpp)
target_compile_features(cluster-dashboard PRIVATE cxx_std_17)
target_compile_options(cluster-dashboard PRIVATE -Wall -Wextra -Wpedantic)
enable_testing()
add_test(NAME http_smoke COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/smoke.sh $<TARGET_FILE:cluster-dashboard> ${CMAKE_CURRENT_SOURCE_DIR}/index.html)
set_tests_properties(http_smoke PROPERTIES TIMEOUT 15)

add_executable(registry-test registry_test.cpp)
target_compile_features(registry-test PRIVATE cxx_std_17)
add_test(NAME registry COMMAND registry-test)

find_package(OpenSSL REQUIRED)
find_package(Threads REQUIRED)
add_executable(auth-inventory-test auth_inventory_test.cpp)
target_compile_features(auth-inventory-test PRIVATE cxx_std_17)
target_link_libraries(auth-inventory-test PRIVATE OpenSSL::Crypto Threads::Threads)
add_test(NAME auth-inventory COMMAND auth-inventory-test)

target_link_libraries(cluster-dashboard PRIVATE OpenSSL::Crypto)

add_executable(enrollment-test enrollment_test.cpp)
target_compile_features(enrollment-test PRIVATE cxx_std_17)
add_test(NAME enrollment COMMAND enrollment-test)

target_link_libraries(cluster-dashboard PRIVATE Threads::Threads)
