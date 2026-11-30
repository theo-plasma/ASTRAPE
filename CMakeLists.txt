cmake_minimum_required(VERSION 3.20)
project(particles LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Machine for compiling+running is set by driver.sh from [slurm].system in the config toml
set(SYSTEM "lumi" CACHE STRING "Target HPC system (lumi or borg)")
set_property(CACHE SYSTEM PROPERTY STRINGS lumi borg)
message(STATUS "Building for system: ${SYSTEM}")

file(GLOB_RECURSE SOURCES "src/*.cpp")
file(GLOB_RECURSE HEADERS "include/*.hpp")

add_executable(particles main.cpp ${SOURCES})

target_include_directories(particles PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_BINARY_DIR}/generated
)

if(SYSTEM STREQUAL "lumi")
   # ===================================================================
   # LUMI: AMD MI250X (gfx90a), amdclang++ + HIP
   # ===================================================================
   set(CMAKE_CXX_COMPILER amdclang++)
   set(AMDGPU_TARGETS "gfx90a")
   set(AMReX_ROOT "/projappl/project_465002578/amrex/install")

   set(ENV{AMREX_AMD_ARCH} "gfx90a")
   set(ENV{MPICH_GPU_SUPPORT_ENABLED} "1")

   find_package(HIP REQUIRED)
   if(HIP_FOUND)
      target_link_libraries(particles INTERFACE hip::device)
   endif()

   find_package(hiprand REQUIRED)
   if(hiprand_FOUND)
      target_link_libraries(particles INTERFACE hip::hiprand)
   endif()

   find_package(rocrand REQUIRED)
   if(rocrand_FOUND)
      target_link_libraries(particles INTERFACE roc::rocrand)
   endif()

   find_package(rocprim REQUIRED)
   if(rocrand_FOUND)
      target_link_libraries(particles INTERFACE roc::rocprim)
   endif()

   find_package(rocsparse REQUIRED)
   if(rocsparse_FOUND)
      target_link_libraries(particles INTERFACE roc::rocsparse)
   endif()

   find_package(AMReX PATHS ${AMReX_ROOT}/lib/cmake/AMReX/AMReXConfig.cmake)
   find_package(AMReX REQUIRED CONFIG HINTS ${AMReX_ROOT}/lib/cmake)
   if(AMReX_FOUND)
      target_link_libraries(AMReX::amrex_3d INTERFACE ${MPI_LIBRARIES})
      target_link_libraries(particles PUBLIC AMReX::amrex_3d)
   endif()

   find_package(MPI REQUIRED COMPONENTS CXX MPICXX)
   if(MPI_CXX_FOUND)
      target_include_directories(particles PUBLIC ${MPI_INCLUDE_PATH})
      target_link_libraries(particles PUBLIC ${MPI_CXX_LIBRARIES})
   endif()

   find_package(OpenMP)
   if(OpenMP_CXX_FOUND)
      target_link_libraries(particles PUBLIC OpenMP::OpenMP_CXX)
   endif()

   # Enable separable compilation for all HIP targets
   set(CMAKE_HIP_SEPARABLE_COMPILATION ON)

   # Some toolchains also require explicit rdc flags:
   target_compile_options(particles PRIVATE -fgpu-rdc)
   target_link_options(particles PRIVATE -fgpu-rdc)

   set(CMAKE_CXX_FLAGS "-O3 -g -march=native -ffast-math -funroll-loops -fopenmp")
   if(DEFINED ENV{CRAYPE_VERSION})
      execute_process(
          COMMAND CC --cray-print-opts=cflags
          OUTPUT_VARIABLE CRAY_HIP_FLAGS
          OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --offload-arch=gfx90a")

      execute_process(
          COMMAND CC --cray-print-opts=libs
          OUTPUT_VARIABLE CRAY_HIP_LN_FLAGS
          OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${CRAY_HIP_LN_FLAGS}")
   endif()

   target_compile_definitions(particles PRIVATE GPU_BACKEND=GPU_BACKEND_HIP)

elseif(SYSTEM STREQUAL "borg")
   # ===================================================================
   # borg: NVIDIA A10 (sm_86), gcc-12 + nvcc
   # ===================================================================
   # A10 needs cc8.6
   if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES 86)
   endif()
   enable_language(CUDA)

   # Path to the CUDA build of AMReX.
   set(AMReX_ROOT "$ENV{HOME}/sw/amrex-cuda" CACHE PATH "AMReX install prefix")

   # Compile all .cpp files with nvcc
   set_source_files_properties(main.cpp ${SOURCES} PROPERTIES LANGUAGE CUDA)

   # Separable compilation (CUDA equivalent of -fgpu-rdc)
   set_target_properties(particles PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_RESOLVE_DEVICE_SYMBOLS ON
   )

   set(HOST_FLAGS -O3 -g -march=native -ffast-math -funroll-loops -fopenmp)
   list(JOIN HOST_FLAGS "," HOST_FLAGS_CSV)

   target_compile_options(particles PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:${HOST_FLAGS}>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -g -lineinfo --use_fast_math
                                 --extended-lambda --expt-relaxed-constexpr
                                 -Xcompiler=${HOST_FLAGS_CSV}>
   )

   # CUDA libraries 
   # for CUB, used in sorting
   find_package(CUDAToolkit REQUIRED)
   target_link_libraries(particles PRIVATE
      CUDA::cudart
      CUDA::curand
      CUDA::cusparse
   )

   find_package(AMReX REQUIRED CONFIG COMPONENTS 3D CUDA MPI)
   if(TARGET AMReX::amrex_3d)
      target_link_libraries(particles PRIVATE AMReX::amrex_3d)
   else()
      target_link_libraries(particles PRIVATE AMReX::amrex)
   endif()

   find_package(MPI REQUIRED COMPONENTS CXX)
   target_link_libraries(particles PRIVATE MPI::MPI_CXX)

   find_package(OpenMP REQUIRED COMPONENTS CXX)
   target_link_libraries(particles PRIVATE OpenMP::OpenMP_CXX)

   target_compile_definitions(particles PRIVATE GPU_BACKEND=GPU_BACKEND_CUDA)

else()
   message(FATAL_ERROR "Unknown SYSTEM='${SYSTEM}'. Use -DSYSTEM=lumi or -DSYSTEM=borg")
endif()
