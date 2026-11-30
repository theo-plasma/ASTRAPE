#pragma once 
#include "../backend.hpp"

using namespace std;

struct Cell {
    int id;
    size_t count = 0;
    size_t* particle_indices;  // Preallocated array
    int write_index = 0;    // Current location in the particle-indices array

    uint64_t weight;    // total weight of the cell

    // This cell's indices in the ElecDataPtrs array
    size_t start;
    size_t stop;
};

// Used just for the initial stages where we only need the count
// To initialise the necessary structs
struct CellDevice {
    int id;
    int count;
};

// Helper function
GPU_HOST GPU_DEVICE int cellID(double x, double y, double z, float dx, float dy, 
    float dz, int nx, int ny, int nz) {

    // Get cell ID in gridspace
    int X = static_cast<int>(x / dx);
    int Y = static_cast<int>(y / dy);
    int Z = static_cast<int>(z / dz);

    // Ensure cell ID within valid range
    X = min(max(X, 0), nx - 1);
    Y = min(max(Y, 0), ny - 1);
    Z = min(max(Z, 0), nz - 1);

    // Get 1D-array equivalent
    int cellID = X + Y * nx + Z * nx * ny;

    return cellID;
  
}
