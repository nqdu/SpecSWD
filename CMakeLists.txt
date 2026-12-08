#  CMakeLists.txt

cmake_minimum_required(VERSION 3.25.0)

################## compiler options ##################
# compiler
set(CMAKE_CXX_COMPILER          ${CXX})
set(CMAKE_C_COMPILER            ${CC})
set(CMAKE_Fortran_COMPILER          ${FC})

# compiler flags
set(CMAKE_CXX_FLAGS             ${CXXFLAGS}) 

################## dependencies ##################
# preferred installation prefix of dependencies
set(EIGEN_INC                 ${EIGEN_INC})

option(BUILD_LIBS "BUILD_LIBS" OFF)
option(BUILD_TESTS "BUILD_TESTS" ON)
option(SPECSWD_EGN_DOUBLE "Use double precision for generalized Schur solves" ON)
option(SPECSWD_REGULAR_SCHUR "Reduce nonsingular pencils to ordinary Schur, with QZ fallback" ON)

if(SPECSWD_EGN_DOUBLE)
  add_compile_definitions(SPECSWD_EGN_DOUBLE)
endif()
if(SPECSWD_REGULAR_SCHUR)
  add_compile_definitions(SPECSWD_REGULAR_SCHUR)
endif()

# set default values
macro(setDefault var val)
if(NOT DEFINED ${var})
set(${var} ${val})
endif()
endmacro()
setDefault(EIGEN_INC   "~/software/eigen-5.0.0")

# project
# Use one deployment target for Clang and gfortran, whose defaults can differ.
# Set it before project() so compiler checks use the same target as the build.
if(CMAKE_HOST_APPLE AND NOT CMAKE_OSX_DEPLOYMENT_TARGET)
  set(_specswd_macos_target "$ENV{MACOSX_DEPLOYMENT_TARGET}")
  if(NOT _specswd_macos_target)
    execute_process(COMMAND /usr/bin/sw_vers -productVersion
      OUTPUT_VARIABLE _specswd_macos_target OUTPUT_STRIP_TRAILING_WHITESPACE
      COMMAND_ERROR_IS_FATAL ANY)
  endif()
  set(CMAKE_OSX_DEPLOYMENT_TARGET "${_specswd_macos_target}" CACHE STRING
    "Minimum macOS version to target for all compilers" FORCE)
endif()
project(specswd LANGUAGES C CXX Fortran)

# build type 
set(CMAKE_BUILD_TYPE RELEASE)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_Fortran_MODULE_DIRECTORY ${PROJECT_SOURCE_DIR}/build/obj)

################# cmake setup #################
set(CMAKE_CXX_FLAGS  "-g -Wall -DEIGEN_DONT_PARALLELIZE")
set(EXECUTABLE_OUTPUT_PATH ${PROJECT_SOURCE_DIR}/bin)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU") 
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
  set(CMAKE_Fortran_FLAGS  "${CMAKE_Fortran_FLAGS} -march=native -ffixed-line-length-none")
  #set(CMAKE_CXX_FLAGS_RELEASE  "-O0 -D_GLIBCXX_DEBUG")
elseif (CMAKE_CXX_COMPILER_ID MATCHES "Intel")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -xHost -DEIGEN_STRONG_INLINE=inline")
  set(CMAKE_Fortran_FLAGS  "${CMAKE_Fortran_FLAGS} -xHost -extend-source")
else ()
  set(CMAKE_Fortran_FLAGS  "${CMAKE_Fortran_FLAGS} -march=native -ffixed-line-length-none")
  set(CMAKE_CXX_FLAGS_RELEASE  "${CMAKE_CXX_FLAGS_RELEASE} -march=native")
  #set(CMAKE_CXX_FLAGS_RELEASE  "-O0 -D_GLIBCXX_DEBUG")
endif()

set(CMAKE_VERBOSE_MAKEFILE off)

################# find packages #################
# eigen
include_directories(${EIGEN_INC})

# lapack
set(CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
include(SpecSWDLapack)
set(CMAKE_CXX_FLAGS  "${CMAKE_CXX_FLAGS} -DEIGEN_USE_LAPACKE")

find_package(HDF5 REQUIRED COMPONENTS C)

#find_package(OpenMP REQUIRED)
if (OPENMP_FOUND)
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
    set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${OpenMP_EXE_LINKER_FLAGS}")
    include_directories(${OpenMP_CXX_INCLUDE_DIRS})
endif()

# google test if required
if(BUILD_TESTS)
  include(FetchContent)
  enable_testing()
  set(INSTALL_GTEST OFF CACHE BOOL "Disable installation rules for GTest." FORCE)
  FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        main 
    SOURCE_DIR ${PROJECT_SOURCE_DIR}/external/googletest 
  )
  FetchContent_MakeAvailable(googletest)
endif()

################# include paths #################
include_directories(${PROJECT_SOURCE_DIR}/src)
include_directories(${PROJECT_SOURCE_DIR}/include)

# subs
add_subdirectory(${PROJECT_SOURCE_DIR}/src/shared)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/mesh)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/vti)
add_subdirectory(${PROJECT_SOURCE_DIR}/src/aniso)
if(BUILD_TESTS)
  add_subdirectory(${PROJECT_SOURCE_DIR}/tests)
endif()

# check build libraries
if(BUILD_LIBS) 
  find_package(Python3 COMPONENTS Interpreter Development)
  find_package(pybind11 CONFIG)
  add_subdirectory(src/cps330)
  add_subdirectory(src/libswd)
endif()
