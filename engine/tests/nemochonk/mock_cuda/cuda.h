#pragma once
// Test-only minimal CUDA Driver API VMM stub for CPU unit testing of ncx::KvArena.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

enum CUresult {
    CUDA_SUCCESS = 0,
    CUDA_ERROR_OUT_OF_MEMORY = 2,
    CUDA_ERROR_UNKNOWN = 999,
};

typedef int CUdevice;
typedef unsigned long long CUdeviceptr;
typedef unsigned long long CUmemGenericAllocationHandle;

enum CUdevice_attribute {
    CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102,
};

enum CUmemAllocationGranularity_flags {
    CU_MEM_ALLOC_GRANULARITY_MINIMUM = 0,
};

enum CUmemAllocationType {
    CU_MEM_ALLOCATION_TYPE_PINNED = 1,
};

enum CUmemLocationType {
    CU_MEM_LOCATION_TYPE_DEVICE = 1,
};

enum CUmemAccess_flags {
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3,
};

struct CUmemLocation {
    CUmemLocationType type;
    int id;
};

struct CUmemAllocationProp {
    CUmemAllocationType type;
    CUmemLocation location;
};

struct CUmemAccessDesc {
    CUmemLocation location;
    CUmemAccess_flags flags;
};

enum cudaDriverEntryPointQueryResult {
    cudaDriverEntryPointSuccess = 0,
    cudaDriverEntryPointSymbolNotFound = 1,
};

constexpr unsigned long long cudaEnableDefault = 0;

CUresult cuDeviceGetAttribute(int* pi, CUdevice_attribute attrib, CUdevice dev);
CUresult cuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop, CUmemAllocationGranularity_flags option);
CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr, unsigned long long flags);
CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size);
CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size, const CUmemAllocationProp* prop, unsigned long long flags);
CUresult cuMemRelease(CUmemGenericAllocationHandle handle);
CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle handle, unsigned long long flags);
CUresult cuMemUnmap(CUdeviceptr ptr, size_t size);
CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count);

inline cudaError_t cudaGetDriverEntryPoint(const char* symbol, void** funcPtr, unsigned long long /*flags*/, cudaDriverEntryPointQueryResult* status) {
    void* p = nullptr;
    if (std::strcmp(symbol, "cuDeviceGetAttribute") == 0) p = reinterpret_cast<void*>(&cuDeviceGetAttribute);
    else if (std::strcmp(symbol, "cuMemGetAllocationGranularity") == 0) p = reinterpret_cast<void*>(&cuMemGetAllocationGranularity);
    else if (std::strcmp(symbol, "cuMemAddressReserve") == 0) p = reinterpret_cast<void*>(&cuMemAddressReserve);
    else if (std::strcmp(symbol, "cuMemAddressFree") == 0) p = reinterpret_cast<void*>(&cuMemAddressFree);
    else if (std::strcmp(symbol, "cuMemCreate") == 0) p = reinterpret_cast<void*>(&cuMemCreate);
    else if (std::strcmp(symbol, "cuMemRelease") == 0) p = reinterpret_cast<void*>(&cuMemRelease);
    else if (std::strcmp(symbol, "cuMemMap") == 0) p = reinterpret_cast<void*>(&cuMemMap);
    else if (std::strcmp(symbol, "cuMemUnmap") == 0) p = reinterpret_cast<void*>(&cuMemUnmap);
    else if (std::strcmp(symbol, "cuMemSetAccess") == 0) p = reinterpret_cast<void*>(&cuMemSetAccess);
    if (!p) {
        if (funcPtr) *funcPtr = nullptr;
        if (status) *status = cudaDriverEntryPointSymbolNotFound;
        return cudaErrorUnknown;
    }
    if (funcPtr) *funcPtr = p;
    if (status) *status = cudaDriverEntryPointSuccess;
    return cudaSuccess;
}
