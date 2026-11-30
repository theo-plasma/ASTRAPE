#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <sstream>
#include <string>
#include <algorithm>
#include <cstdio>   // fprintf
#include <cstdlib>  // for abort
#include <string_view> 



// ---------------------------------------------------------------------------
// Backend selection:
//   -DGPU_BACKEND=GPU_BACKEND_CUDA   or   -DGPU_BACKEND=GPU_BACKEND_HIP
// ---------------------------------------------------------------------------
#define GPU_BACKEND_CUDA 1
#define GPU_BACKEND_HIP  2

#ifndef GPU_BACKEND
  #error "No GPU backend defined! Define -DGPU_BACKEND=GPU_BACKEND_CUDA or -DGPU_BACKEND=GPU_BACKEND_HIP"
#endif

#if GPU_BACKEND == GPU_BACKEND_CUDA
  #include <cuda_runtime.h>
  #include <curand_kernel.h>    // for random numbers
  #include <cub/device/device_radix_sort.cuh>   // for sorting
#elif GPU_BACKEND == GPU_BACKEND_HIP
  #include <hip/hip_runtime.h>
  #include <hiprand_kernel.h>   // for random numbers
  #include <rocprim/rocprim.hpp>    // for sorting
#else
  #error "Invalid GPU_BACKEND value. Use GPU_BACKEND_CUDA or GPU_BACKEND_HIP."
#endif

namespace gpu {

    // Only really used for mem prefetch
    enum class GPUDevice {
        CPU,
        GPU,
        ID 
    };

    // ---------------------------------------------------------------------------
    // Backend-specific aliases and wrappers
    // ---------------------------------------------------------------------------
    #if GPU_BACKEND == GPU_BACKEND_CUDA

    using Error      = cudaError_t;
    using Stream     = cudaStream_t;
    using DeviceProp = cudaDeviceProp;

    inline const char* error_string(Error e) noexcept{ 
        return cudaGetErrorString(e); 
    }

    inline Error success_code() { 
        return cudaSuccess; 
    }

    inline Error get_last_error() {  // resets the last error
        return cudaGetLastError();
    }

    inline Error peek_last_error() { // does not reset the last error
        return cudaPeekAtLastError();
    }

    inline Error get_device(int* d) { 
        return cudaGetDevice(d); 
    }

    inline Error get_device_count(int& d) {
        return cudaGetDeviceCount(&d);
    }

    inline Error set_device(int d) { 
        return cudaSetDevice(d); 
    }

    inline Error get_device_props(DeviceProp prop, int& d) {
        return cudaGetDeviceProperties(&prop, d);
    }
    
    inline Error device_synchronize() { 
        return cudaDeviceSynchronize(); 
    }

    inline Error stream_create(Stream* s) { 
        return cudaStreamCreate(s); 
    }

    inline Error stream_destroy(Stream s) { 
        return cudaStreamDestroy(s); 
    }

    inline Error stream_synchronize(Stream s) {
        return cudaStreamSynchronize(s);
    }

    inline Error malloc(void** p, std::size_t n) { 
        return cudaMalloc(p, n); 
    }

    inline Error free(void* p) { 
        return cudaFree(p); 
    }

    inline Error memset_sync(void* dst, int value, std::size_t nbytes) {
        return cudaMemset(dst, value, nbytes);
    }

    inline Error memset_async(void* dst, int value, std::size_t nbytes, Stream s = 0) {
        return cudaMemsetAsync(dst, value, nbytes, s);
    }

    inline Error malloc_managed(void** p, std::size_t n) {
        return cudaMallocManaged(p, n);
    }

    inline Error mem_prefetch_async(const void* ptr, std::size_t n, int device, Stream s=0) {
        return cudaMemPrefetchAsync(ptr, n, device, s);
    }

    inline Error mem_get_info(std::size_t* free_b, std::size_t* total_b) {
        return cudaMemGetInfo(free_b, total_b);
    }

    inline Error memcpy_h2d(void* dst, const void* src, std::size_t n, Stream s=0) {
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s);
    }

    inline Error memcpy_d2h(void* dst, const void* src, std::size_t n, Stream s=0) {
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s);
    }

    inline Error memcpy_d2d(void* dst, const void* src, std::size_t n, Stream s=0) {
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s);
    }

    inline Error memcpy_sync(void* dst, const void* src, std::size_t n, int kind) {
        return cudaMemcpy(dst, src, n, static_cast<cudaMemcpyKind>(kind));
    }

    inline Error get_device_properties(DeviceProp* prop, int device) {
        return cudaGetDeviceProperties(prop, device);
    }

    inline int gpu_backend_device_id(GPUDevice id) {
        if (id == GPUDevice::CPU) return cudaCpuDeviceId;

        if (id == GPUDevice::GPU) {
            int dev;
            Error err = get_device(&dev);
            return dev;
        }

        std::cout << "Invalid device ID for memory prefetch!" << std::endl;
        return -1;
        
    }

    #elif GPU_BACKEND == GPU_BACKEND_HIP

    using Error      = hipError_t;
    using Stream     = hipStream_t;
    using DeviceProp = hipDeviceProp_t;

    inline const char* error_string(Error e) noexcept { 
        return hipGetErrorString(e); 
    }

    inline Error success_code() { 
        return hipSuccess; 
    }

    inline Error get_last_error() {  // resets the last error
        return hipGetLastError();
    }

    inline Error peek_last_error() { // does not reset the last error
        return hipPeekAtLastError();
    }

    inline Error get_device(int* d) { 
        return hipGetDevice(d); 
    }

    inline Error get_device_count(int& d) {
        return hipGetDeviceCount(&d);
    }

    inline Error get_device_props(DeviceProp prop, int& d) {
        return hipGetDeviceProperties(&prop, d);
    }

    inline Error set_device(int d) { 
        return hipSetDevice(d); 
    }

    inline Error device_synchronize() { 
        return hipDeviceSynchronize(); 
    }

    inline Error stream_create(Stream* s) { 
        return hipStreamCreate(s); 
    }

    inline Error stream_destroy(Stream s) { 
        return hipStreamDestroy(s); 
    }

    inline Error stream_synchronize(Stream s) {
        return hipStreamSynchronize(s);
    }

    inline Error malloc(void** p, std::size_t n) { 
        return hipMalloc(p, n); 
    }

    inline Error free(void* p) { 
        return hipFree(p); 
    }

    inline Error memset_sync(void* dst, int value, std::size_t nbytes) {
        return hipMemset(dst, value, nbytes);
    }

    inline Error memset_async(void* dst, int value, std::size_t nbytes, Stream s = 0) {
        return hipMemsetAsync(dst, value, nbytes, s);
    }

    inline Error malloc_managed(void** p, std::size_t n) {
        return hipMallocManaged(p, n);
    }

    inline Error mem_prefetch_async(const void* ptr, std::size_t n, int device, Stream s=0) {
        return hipMemPrefetchAsync(const_cast<void*>(ptr), n, device, s);
    }

    inline Error mem_get_info(std::size_t* free_b, std::size_t* total_b) {
        return hipMemGetInfo(free_b, total_b);
    }

    inline Error memcpy_h2d(void* dst, const void* src, std::size_t n, Stream s=0) {
        return hipMemcpyAsync(dst, src, n, hipMemcpyHostToDevice, s);
    }

    inline Error memcpy_d2h(void* dst, const void* src, std::size_t n, Stream s=0) {
        return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToHost, s);
    }

    inline Error memcpy_d2d(void* dst, const void* src, std::size_t n, Stream s=0) {
        return hipMemcpyAsync(dst, src, n, hipMemcpyDeviceToDevice, s);
    }

    inline Error memcpy_sync(void* dst, const void* src, std::size_t n, int kind) {
        return hipMemcpy(dst, src, n, static_cast<hipMemcpyKind>(kind));
    }

    inline Error get_device_properties(DeviceProp* prop, int device) {
        return hipGetDeviceProperties(prop, device);
    }

    inline int gpu_backend_device_id(GPUDevice id) {
        if (id == GPUDevice::CPU) return hipCpuDeviceId;

        if (id == GPUDevice::GPU) {
            int dev;
            Error err = get_device(&dev);
            return dev;
        }

        std::cout << "Invalid device ID for memory prefetch!" << std::endl;
        return -1;
        
    }

    #endif // backend switch

    // ---------------------------------------------------------------------------
    // Error checking helper
    // ---------------------------------------------------------------------------
    namespace detail {
        inline void throw_on_error(Error e, const char* file, int line, const char* expr) {
            if (e != 0) {
                std::ostringstream oss;
                oss << "GPU error " << static_cast<int>(e) << " at " << file << ":" << line
                    << " (" << expr << "): " << error_string(e);
                throw std::runtime_error(oss.str());
            }
        }
    } // end namespace detail

    // to check after every launch/whatever
    #define GPU_CHECK(expr) do { ::gpu::detail::throw_on_error((expr), __FILE__, __LINE__, #expr); } while(0)
    
    // --- Device pass detection ---
    #if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    #define GPU_DEVICE_PASS 1
    #else
    #define GPU_DEVICE_PASS 0
    #endif

    // Convenience macros to include/exclude code in device or host passes
    // This is more for correct code compilation than execution.
    // As the nvc compiler won't compile anything that "could" be incorrect
    #if GPU_DEVICE_PASS
    #define GPU_IF_HOST(...)   ((void)0)                 // strip in device pass
    #define GPU_IF_DEVICE(...) do { __VA_ARGS__; } while(0)
    #else
    #define GPU_IF_HOST(...)   do { __VA_ARGS__; } while(0)
    #define GPU_IF_DEVICE(...) ((void)0)                 // strip in host pass
    #endif

    // For consistency and easy reading
    #define GPU_KERNEL   __global__
    #define GPU_SHARED   __shared__
    #define GPU_CONSTANT __constant__
    #define GPU_MANAGED  __managed__
    #define GPU_DEVICE   __device__ 
    #define GPU_HOST     __host__

    // ---------------------------------------------------------------------------
    // Kernel launch macro
    //   - HIP path uses hipLaunchKernelGGL and swallows trailing comma for empty args.
    //   - CUDA path uses <<< >>> with a normal parameter list.
    // ---------------------------------------------------------------------------
    #if GPU_BACKEND == GPU_BACKEND_HIP
    #define GPU_LAUNCH_KERNEL(kernel, grid, block, shmem, stream, ...) \
        hipLaunchKernelGGL(kernel, (grid), (block), (shmem), (stream), ##__VA_ARGS__)
    #else
    #define GPU_LAUNCH_KERNEL(kernel, grid, block, shmem, stream, ...) \
        kernel<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)
    #endif

    // ---------------------------------------------------------------------------
    // Launch config helpers
    // ---------------------------------------------------------------------------
    struct LaunchConfig {
    dim3 grid;
    dim3 block;
    std::size_t shmem = 0;
    };

    // Query warp size (NVIDIA=warp, AMD=wavefront)
    // Almost definitely overkill, but just for safety
    inline int warp_size(int device = -1) {
        if (device < 0) { 
            GPU_CHECK(get_device(&device)); 
        }
        DeviceProp prop{};
        GPU_CHECK(get_device_properties(&prop, device));
        return prop.warpSize; 
    }

    inline int max_threads_per_block(int device = -1) {
        if (device < 0) { 
            GPU_CHECK(get_device(&device)); 
        }
        DeviceProp prop{};
        GPU_CHECK(get_device_properties(&prop, device));
        return prop.maxThreadsPerBlock;
    }

    // Default fallback : 4 warps/wavefronts by default 
    inline int default_block_size(int device = -1, int warps_or_waves = 4) {
        const int w = warp_size(device);
        const int maxb = max_threads_per_block(device);
        int b = w * std::max(1, warps_or_waves);
        b = std::min(b, maxb);
        b = std::max(w, (b / w) * w); // ensure multiple of warp/wavefront
        return b;
    }

    // 1D / standard launch config for N elements
    inline LaunchConfig make_launch_1d(std::size_t N, int device = -1, int warps_or_waves = 4, std::size_t shmem = 0) {
        int block = default_block_size(device, warps_or_waves);
        std::size_t grid = (N + block - 1) / block;
        return { dim3(static_cast<unsigned>(grid)), dim3(static_cast<unsigned>(block)), shmem };
    }

    // ---------------------------------------------------------------------------
    // Convenience wrappers
    // ---------------------------------------------------------------------------
    inline void* GPU_MALLOC(std::size_t nbytes) {
        void* p = nullptr;
        GPU_CHECK(malloc(&p, nbytes));
        return p;
    }

    // Overload that prints a specified message if there's an error
    inline void* GPU_MALLOC(std::size_t nbytes, std::string_view context) {
        void* p = nullptr;
        Error e = malloc(&p, nbytes);
        if (e != success_code()) {
            std::ostringstream oss;
            if (!context.empty()) oss << context << " : ";
            oss << error_string(e);
            throw std::runtime_error(oss.str());
        }
        return p;
    }

    inline void* GPU_MALLOC_MANAGED(std::size_t nbytes) {
        void* p = nullptr;
        GPU_CHECK(malloc_managed(&p, nbytes));
        return p;
    }

    // Overload accepting an error message which prints if error triggers
    inline void* GPU_MALLOC_MANAGED(std::size_t nbytes, std::string_view context) {
        void* p = nullptr;
        Error e = malloc_managed(&p, nbytes);
        if (e != success_code()) {
            std::ostringstream oss;
            if (!context.empty()) oss << context << " : ";
            oss << error_string(e);
            throw std::runtime_error(oss.str());
        }
        return p;
    }


    inline void GPU_FREE(void* p) {
        GPU_CHECK(free(p));
    }

    inline void GPU_MEMSET(void* dst, int value, std::size_t nbytes) {
        GPU_CHECK(memset_sync(dst, value, nbytes));
    }

    inline void GPU_MEMSET_ASYNC(void* dst, int value, std::size_t nbytes, Stream s = 0) {
        GPU_CHECK(memset_async(dst, value, nbytes, s));
    }

    inline void GPU_MEM_PREFETCH_ASYNC(const void* ptr, std::size_t nbytes, GPUDevice device, Stream s=0) {
        int id = gpu_backend_device_id(device);
        GPU_CHECK(mem_prefetch_async(ptr, nbytes, id, s));
    }

    inline void GPU_GET_MEM_INFO(std::size_t* free_b, std::size_t* total_b) {
        GPU_CHECK(mem_get_info(free_b, total_b));
    }

    inline void GPU_DEVICE_SYNCHRONIZE() { 
        GPU_CHECK(device_synchronize()); 
    }

    inline Stream GPU_MAKE_STREAM() { 
        Stream s{}; 
        GPU_CHECK(stream_create(&s)); 
        return s; 
    }

    inline void GPU_DESTROY_STREAM(Stream s) { 
        GPU_CHECK(stream_destroy(s)); 
    }

    inline void GPU_STREAM_SYNCHRONIZE(Stream s) { 
        GPU_CHECK(stream_synchronize(s)); 
    }

    inline void GPU_GET_DEVICE_COUNT(int& d) {
        GPU_CHECK(get_device_count(d));
    }

    inline void GPU_GET_DEVICE_PROPS(DeviceProp prop, int d) {
        GPU_CHECK(get_device_props(prop, d));
    }

    inline void GPU_SET_DEVICE(int d) {
        GPU_CHECK(set_device(d));
    }

    // memcpy helpers :
    inline void GPU_MEMCPY_H2D_ASYNC(void* dst, const void* src, std::size_t n, Stream s=0) { 
        GPU_CHECK(memcpy_h2d(dst, src, n, s)); 
    }

    inline void GPU_MEMCPY_D2H_ASYNC(void* dst, const void* src, std::size_t n, Stream s=0) { 
        GPU_CHECK(memcpy_d2h(dst, src, n, s)); 
    }

    inline void GPU_MEMCPY_D2D_ASYNC(void* dst, const void* src, std::size_t n, Stream s=0) { 
        GPU_CHECK(memcpy_d2d(dst, src, n, s)); 
    }

    // quick error check after a kernel launch
    inline void gpu_assert_last_kernel(const char* /*file*/, const char* /*func*/, int /*line*/) {
    #if GPU_BACKEND == GPU_BACKEND_CUDA
    GPU_CHECK(cudaPeekAtLastError());
    #elif GPU_BACKEND == GPU_BACKEND_HIP
    GPU_CHECK(hipPeekAtLastError());
    #endif
    }
    #define GPU_ASSERT_LAST_KERNEL() ::gpu::gpu_assert_last_kernel(__FILE__, __func__, __LINE__)


    // atomic helpers
   __device__ inline unsigned long long GPU_ATOMIC_ADD_LONG(unsigned long long* addr, unsigned long long val) {
        return atomicAdd(addr, val);
    }   // atomic add for 64-bit counters

    // overload in case compiler complains
    __device__ inline uint64_t GPU_ATOMIC_ADD_LONG(uint64_t* addr, uint64_t val) {
        
        static_assert(sizeof(uint64_t) == sizeof(unsigned long long), "size mismatch");
        
        return atomicAdd(reinterpret_cast<unsigned long long*>(addr),
                     static_cast<unsigned long long>(val));
    }


    // atomic add for size_t
    __device__ inline size_t GPU_ATOMIC_ADD_SIZE_T(size_t* addr, size_t val) {
    #if SIZE_MAX == UINT_MAX
        // 32-bit size_t
        return atomicAdd(reinterpret_cast<unsigned int*>(addr), static_cast<unsigned int>(val));
    #else
        // 64-bit size_t
        return atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
    #endif
    }


    
// ===========================================================================
// RNG 
// ===========================================================================
    namespace rng {

        // Same generator offered by both hip and cuda

        #if GPU_BACKEND == GPU_BACKEND_CUDA
            using state_t = curandStateMRG32k3a;   

        #elif GPU_BACKEND == GPU_BACKEND_HIP
            using state_t = hiprandStateMRG32k3a;

        #endif

        // ---------------------------- Init ----------------------------------------
        // Initialize RNG state. Pass a global seed and a unique
        // subsequence per thread/particle (e.g., idx), and optionally an offset.
        __device__ inline void init(state_t* s, unsigned long long seed,
                                    unsigned long long subsequence, unsigned long long offset = 0ULL) {
        
            #if GPU_BACKEND == GPU_BACKEND_CUDA
                curand_init(seed, subsequence, offset, s);
            #else
                hiprand_init(seed, subsequence, offset, s);
            #endif
        }

        // ---------------------------- Draws ---------------------------------------
        // cuRAND/hipRAND uniform returns a value in (0, 1].
        // Collision code requires (0, 1), so we re-draw if we hit exactly 1.
        __device__ inline float uniform_open01(state_t& s) {

            #if GPU_BACKEND == GPU_BACKEND_CUDA
                float r = curand_uniform(&s);
            #else
                float r = hiprand_uniform(&s);
            #endif

            if (r == 1.0f) {

                #if GPU_BACKEND == GPU_BACKEND_CUDA
                    r = curand_uniform(&s);
                #else
                    r = hiprand_uniform(&s);
                #endif

            }

            return r;
        }

        __device__ inline double uniform_open01_double(state_t& s) {
            
            #if GPU_BACKEND == GPU_BACKEND_CUDA
                double r = curand_uniform_double(&s);
            #else
                double r = hiprand_uniform_double(&s);
            #endif
            
            if (r == 1.0) {
                #if GPU_BACKEND == GPU_BACKEND_CUDA
                    r = curand_uniform_double(&s);
                #else
                    r = hiprand_uniform_double(&s);
                #endif
            }

            return r;
        }

        // 32-bit and 64-bit unsigned integers
        __device__ inline unsigned int u32(state_t& s) {
            
            #if GPU_BACKEND == GPU_BACKEND_CUDA
                return curand(&s);
            #else
                return hiprand(&s);
            #endif
        }

        __device__ inline unsigned long long u64(state_t& s) {

            const unsigned int hi = u32(s);
            const unsigned int lo = u32(s);
            
            return (static_cast<unsigned long long>(hi) << 32) | lo;
        }

        // ---------------------------- Utilities -----------------------------------
        // Lightweight mix-hash that works on host and device
        __host__ __device__ inline unsigned int hash(unsigned int a) {
            
            a = (a ^ 61u) ^ (a >> 16);
            a = a + (a << 3);
            a = a ^ (a >> 4);
            a = a * 0x27d4eb2du;
            a = a ^ (a >> 15);

            return a;
        }

    } // namespace rng

// ===========================================================================
// SORTING
// ===========================================================================
    namespace sorting {

        // radix sort pairs wrapper.
        template <class KeyT, class ValT>
        inline Error radixSortPairs(void* d_temp_storage, size_t& temp_storage_bytes,
                                    const KeyT* d_keys_in, KeyT* d_keys_out,
                                    const ValT* d_vals_in, ValT* d_vals_out,
                                    std::size_t num_items, int begin_bit = 0,
                                    int end_bit = sizeof(KeyT) * 8,
                                    Stream stream = nullptr,
                                    bool debug_synchronous = false) {
            #if GPU_BACKEND == GPU_BACKEND_HIP
            return rocprim::radix_sort_pairs(
                d_temp_storage, temp_storage_bytes,
                d_keys_in, d_keys_out,
                d_vals_in, d_vals_out,
                num_items,
                begin_bit, end_bit,
                stream,
                debug_synchronous);
            #elif GPU_BACKEND == GPU_BACKEND_CUDA
            // CUB takes int-ish count; cast if needed
            return cub::DeviceRadixSort::SortPairs(
                d_temp_storage, temp_storage_bytes,
                d_keys_in, d_keys_out,
                d_vals_in, d_vals_out,
                static_cast<int>(num_items),
                begin_bit, end_bit,
                stream,
                debug_synchronous);
            #endif
        }

        // Just a wrapper that checks for errors
        template <class KeyT, class ValT>
        inline void radixSort(void* d_temp_storage, size_t& temp_storage_bytes,
                                    const KeyT* d_keys_in, KeyT* d_keys_out,
                                    const ValT* d_vals_in, ValT* d_vals_out,
                                    std::size_t num_items, int begin_bit = 0,
                                    int end_bit = sizeof(KeyT) * 8,
                                    Stream stream = nullptr,
                                    bool debug_synchronous = false){

            GPU_CHECK(radixSortPairs(d_temp_storage, temp_storage_bytes,
                d_keys_in, d_keys_out,
                d_vals_in, d_vals_out,
                num_items,
                begin_bit, end_bit,
                stream,
                debug_synchronous));

        }


    } // namespace sorting


} // namespace gpu
