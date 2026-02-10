cmake_minimum_required(VERSION 3.5)
project(DiracSourceGetFem)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 静态链接选项 - 增强版
option(STATIC_BUILD "Build with static linking" OFF)
if(STATIC_BUILD)
    message(STATUS "Building with static linking")
    
    # 设置静态链接标志
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static")
    
    # 尝试查找静态库
    set(CMAKE_FIND_LIBRARY_SUFFIXES .a ${CMAKE_FIND_LIBRARY_SUFFIXES})
    
    # 设置库查找偏好
    set(CMAKE_FIND_LIBRARY_PREFERENCES STATIC SHARED)
    
    # 对于某些系统，需要额外的静态链接标志
    if(CMAKE_SYSTEM_NAME MATCHES "Linux")
        set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -static-libgcc -static-libstdc++")
    endif()
    
    # 设置编译标志以避免动态库依赖
    add_compile_options(-static)
endif()

# 查找需要的库
find_package(Threads REQUIRED)

# MPI 是可选的 - 默认禁用
option(ENABLE_MPI "Enable MPI parallel support" OFF)
if(ENABLE_MPI)
    find_package(MPI)
    if(MPI_FOUND)
        message(STATUS "MPI found: ${MPI_CXX_LIBRARIES}")
        add_definitions(-DGETFEM_PARA_LEVEL=1)
    else()
        message(WARNING "MPI not found, building without MPI support")
        add_definitions(-DGETFEM_PARA_LEVEL=0)
        set(MPI_CXX_LIBRARIES "")
    endif()
else()
    message(STATUS "MPI disabled by default")
    add_definitions(-DGETFEM_PARA_LEVEL=0)
    set(MPI_CXX_LIBRARIES "")
endif()

# 添加可执行文件
add_executable(dirac_3d src/dirac_3d.cpp)

# 查找 GetFEM 库
message(STATUS "Looking for GetFEM library...")

# 设置包含目录
include_directories(/usr/include include)

# 查找 GetFEM 库
find_library(GETFEM_LIBRARY getfem
    PATHS
        /usr/lib
        /usr/local/lib
        /opt/local/lib
        $ENV{GETFEM_PREFIX}/lib
)

if(GETFEM_LIBRARY)
    message(STATUS "Found GetFEM library: ${GETFEM_LIBRARY}")
    set(getfem_LIBRARIES ${GETFEM_LIBRARY})
else()
    message(FATAL_ERROR "GetFEM library not found. Please install GetFEM++ or set GETFEM_PREFIX environment variable.")
endif()

# 查找其他 GetFEM 依赖库
find_library(GETFEM_BGEOT_LIBRARY bgeot)
if(GETFEM_BGEOT_LIBRARY)
    message(STATUS "Found bgeot library: ${GETFEM_BGEOT_LIBRARY}")
    list(APPEND getfem_LIBRARIES ${GETFEM_BGEOT_LIBRARY})
endif()

# 查找其他依赖库
find_library(SUPERLU_LIB superlu)
find_library(BLAS_LIB blas)
find_library(LAPACK_LIB lapack)

if(NOT SUPERLU_LIB)
    message(WARNING "SuperLU library not found, trying superlu_5")
    find_library(SUPERLU_LIB superlu_5)
endif()

if(NOT BLAS_LIB)
    message(WARNING "BLAS library not found")
    set(BLAS_LIB "")
endif()

if(NOT LAPACK_LIB)
    message(WARNING "LAPACK library not found")
    set(LAPACK_LIB "")
endif()

# 链接库 - 链接getfem和SuperLU
target_link_libraries(dirac_3d
    ${getfem_LIBRARIES}
    ${SUPERLU_LIB}
    ${BLAS_LIB}
    ${LAPACK_LIB}
    pthread
    ${CMAKE_THREAD_LIBS_INIT}
    ${MPI_CXX_LIBRARIES}
    -static-libgcc
    -static-libstdc++
)



