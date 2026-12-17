cmake_minimum_required(VERSION 3.20)
project(Kinesis VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(kinesis_core STATIC
    src/math/geometry.cpp
    src/rig/humanoid_rig.cpp
    src/rig/kinematics.cpp
    src/physics/joint_solver.cpp
    src/world/collision.cpp
    src/physics/contact_solver.cpp
    src/sim/behavior_mixer.cpp
    src/sim/simulation_engine.cpp
    src/behaviors/balance_behaviors.cpp
    src/behaviors/fall_reflex_behaviors.cpp
    src/behaviors/perturbation_behaviors.cpp
    src/sim/command_bus.cpp
)

target_include_directories(kinesis_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

if(MSVC)
    target_compile_options(kinesis_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(kinesis_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

enable_testing()

function(kinesis_add_test target_name test_name source_file)
    add_executable(${target_name} ${source_file})
    target_link_libraries(${target_name} PRIVATE kinesis_core)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive-)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME ${test_name} COMMAND ${target_name})
endfunction()

kinesis_add_test(kinesis_test_math MathAndGeometry tests/test_math.cpp)
kinesis_add_test(kinesis_test_rig HumanoidRigAndKinematics tests/test_rig.cpp)
kinesis_add_test(kinesis_test_joint_solver JointActuatorsAndSolver tests/test_joint_solver.cpp)
kinesis_add_test(kinesis_test_collision CollisionAndWorldContacts tests/test_collision.cpp)
kinesis_add_test(kinesis_test_simulation SimulationLoopAndDualMode tests/test_simulation.cpp)
kinesis_add_test(kinesis_test_balance BalanceAndStepping tests/test_balance.cpp)
kinesis_add_test(kinesis_test_integration BehaviorsAndIntegration tests/test_behaviors_integration.cpp)

find_package(OpenGL QUIET)
find_package(glfw3 QUIET)
if(OpenGL_FOUND AND glfw3_FOUND)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(CAIRO QUIET IMPORTED_TARGET cairo)
    endif()
    add_executable(kinesis_playroom apps/playroom/main.cpp)
    target_compile_definitions(kinesis_playroom PRIVATE ROWAN_FILE="${CMAKE_CURRENT_SOURCE_DIR}/assets/Rowan/rowan.kin")
    target_link_libraries(kinesis_playroom PRIVATE kinesis_core OpenGL::GL OpenGL::GLU glfw)
    find_package(OpenMP QUIET COMPONENTS CXX)
    if(TARGET OpenMP::OpenMP_CXX)
        target_link_libraries(kinesis_playroom PRIVATE OpenMP::OpenMP_CXX)
    endif()
    if(TARGET PkgConfig::CAIRO)
        target_link_libraries(kinesis_playroom PRIVATE PkgConfig::CAIRO)
        target_compile_definitions(kinesis_playroom PRIVATE HAVE_CAIRO)
    endif()
    if(MSVC)
        target_compile_options(kinesis_playroom PRIVATE /W4 /permissive-)
    else()
        target_compile_options(kinesis_playroom PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endif()
