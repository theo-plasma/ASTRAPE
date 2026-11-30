#include <vector>
#include <cassert>
#include <iostream>
#include <mpi.h>
#include <omp.h>
#include <utility>
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include "../backend.hpp"
#include "../electron.hpp"
#include "../init_conditions.hpp"
#include "../partition.hpp"
#include "../shuffle.hpp"
#include "../basic.hpp"
#include "reorder_fields.hpp"
#include "sort.hpp"
#include "cell.hpp"
#include "print.hpp"
#include "heuristics.hpp"
#include "verbosity.hpp"
#include "collect.hpp"

using namespace std;

// Several nested namespaces to avoid polluting the global one

namespace Reweight {
    
    namespace Cells {
        
        GPU_KERNEL void count_cell_params(ElectronDataPtrs data, int* cell_counts, 
            uint64_t* cell_weights, size_t n_particles,
            int ncells, float dx, float dy, float dz, int nx, int ny, int nz) {

            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n_particles) {

                if (data.alive[i]) {

                    int cell_idx = cellID(data.x[i], data.y[i], data.z[i], dx, dy, dz, nx, ny, nz);
                    
                    if (cell_idx >= 0 && cell_idx < ncells) {
                        atomicAdd(&cell_counts[cell_idx], 1);
                        GPU_ATOMIC_ADD_LONG(&(cell_weights[cell_idx]), data.weight[i]);
                    }
                }

            }
        }

        GPU_HOST inline void computeLocalCellParams(ElectronDataPtrs& data, 
            size_t local_n, vector<int>& local_cell_counts, 
            vector<uint64_t>& local_cell_weights) {
       
            int ncells = InitConditions::ncells;

            // Allocate and zero device-side cell counts
            int* d_cell_counts = static_cast<int*>(GPU_MALLOC(ncells * sizeof(int)));
            GPU_MEMSET(d_cell_counts, 0, ncells * sizeof(int));

            // Allocate and zero device-side cell weights
            uint64_t* d_cell_weights = static_cast<uint64_t*>(GPU_MALLOC(ncells * sizeof(uint64_t)));
            GPU_MEMSET(d_cell_weights, 0, ncells * sizeof(uint64_t));

            // Get cell sizes and grid dimensions for readability
            float dx = InitConditions::l_x / InitConditions::cell_x;
            float dy = InitConditions::l_y / InitConditions::cell_y;
            float dz = InitConditions::l_z / InitConditions::cell_z;

            int nx = InitConditions::cell_x;
            int ny = InitConditions::cell_y;
            int nz = InitConditions::cell_z;

            // Launch kernel to count cell weights and populations
            auto cfg = make_launch_1d(local_n);
            GPU_LAUNCH_KERNEL(count_cell_params, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, d_cell_counts, d_cell_weights, local_n, ncells, 
                dx, dy, dz, nx, ny, nz);
            GPU_DEVICE_SYNCHRONIZE();

            // Copy results back to host
            local_cell_counts.resize(ncells);
            GPU_MEMCPY_D2H_ASYNC(local_cell_counts.data(), d_cell_counts, ncells * sizeof(int));

            local_cell_weights.resize(ncells);
            GPU_MEMCPY_D2H_ASYNC(local_cell_weights.data(), d_cell_weights, ncells * sizeof(uint64_t));
      
            // Cleanup
            GPU_FREE(d_cell_counts);
            GPU_FREE(d_cell_weights);
            
        }


        GPU_DEVICE inline int findCellIndex(int cell_id, const int* selected_ids, int n_selected) {
            for (int i = 0; i < n_selected; i++) {
                if (selected_ids[i] == cell_id) return i;
            }
            return -1;
        }

        GPU_KERNEL void assign_particles_to_cells(ElectronDataPtrs data, size_t n_particles,
            Cell* cells, int* selected_cell_ids, int n_selected,
            float dx, float dy, float dz, int nx, int ny, int nz) {

            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_particles || !data.alive[i]) return;

            int cell_id = cellID(data.x[i], data.y[i], data.z[i], dx, dy, dz, nx, ny, nz);
            int idx = findCellIndex(cell_id, selected_cell_ids, n_selected);

            if (idx >= 0) {

                int write_pos = atomicAdd(&cells[idx].write_index, 1);
                cells[idx].particle_indices[write_pos] = i;

            }
        }


        // Chooses which cells should be resampled and creates cell array
        GPU_HOST inline Cell* select(ElectronDataPtrs& data, size_t* local_n, int master, int rank, 
            int size, size_t global_pop, int& local_ncell) {
            bool is_master = (rank == master);
      
            int ncells = InitConditions::ncells;

            // Compute local cell counts
            vector<int> local_cell_counts;
            vector<uint64_t> local_cell_weights;
            computeLocalCellParams(data, *local_n, local_cell_counts, local_cell_weights);

            // Select cells to resample (local)
            // Fills in: index, count, and weight
            vector<Cell> local_cells_to_resample;
            ChanrionNeubert::selectCellsToResample(local_cell_counts, local_cell_weights, 
                local_cells_to_resample, rank);

            // How many cells for THIS rank to resample
            local_ncell = local_cells_to_resample.size();
            if (Verbosity::chatty) printf("Rank %d has selected %d cells to resample! \n", 
                rank, local_ncell);

            // Place cells to be resampled in managed memory
            Cell* d_cells_to_resample = nullptr;
            if (local_ncell > 0) {
                d_cells_to_resample = static_cast<Cell*>(GPU_MALLOC_MANAGED(local_ncell * sizeof(Cell)));
            }

            // Need an array of IDs of chosen cells to assign particles
            int* d_selected_ids = nullptr;
            if (local_ncell > 0){
                d_selected_ids = static_cast<int*>(GPU_MALLOC_MANAGED(local_ncell * sizeof(int)));
            }

            // Copy vector in to the array
            // Since array exists in managed memory, this works
            #pragma omp parallel for
            for (int i = 0; i < local_ncell; i++) {
                d_cells_to_resample[i] = local_cells_to_resample[i];
                d_selected_ids[i] = d_cells_to_resample[i].id;
            }

            // Allocate room for the particle index array
            // set to zero for good meausre
            for (int i = 0; i < local_ncell; i++) {
                size_t num = d_cells_to_resample[i].count;
                d_cells_to_resample[i].particle_indices = nullptr;
                if (num > 0) {
                    d_cells_to_resample[i].particle_indices = static_cast<size_t*>(GPU_MALLOC_MANAGED(num * sizeof(size_t)));
                    GPU_MEMSET(d_cells_to_resample[i].particle_indices, 0, num * sizeof(size_t));
                }
            }    

            // For readability
            float dx = InitConditions::l_x / InitConditions::cell_x;
            float dy = InitConditions::l_y / InitConditions::cell_y;
            float dz = InitConditions::l_z / InitConditions::cell_z;
            int nx = InitConditions::cell_x;
            int ny = InitConditions::cell_y;
            int nz = InitConditions::cell_z;

            // Put particles in their cells
            auto cfg = make_launch_1d(*local_n);
            GPU_LAUNCH_KERNEL(assign_particles_to_cells, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, *local_n,
                d_cells_to_resample, d_selected_ids, local_ncell,
                dx, dy, dz, nx, ny, nz);
            GPU_DEVICE_SYNCHRONIZE();

            // Don't need this anymore
            GPU_FREE(d_selected_ids);

            return d_cells_to_resample;

        }
    }

    namespace Permutation {
        
        GPU_KERNEL void add_cell_particles(Cell cell, size_t* permutation, 
            bool* is_selected, int* perm_counter) {

            int tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= cell.count) return;

            size_t idx = cell.particle_indices[tid];

            int perm_pos = atomicAdd(perm_counter, 1);
            permutation[perm_pos] = idx;

            is_selected[idx] = true;

        }

        GPU_KERNEL void add_alive_non_cell_particles(ElectronDataPtrs data, 
            size_t* permutation, bool* is_selected, int* perm_counter, size_t max) { 
            
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= max) return;

            if (data.alive[i] && !is_selected[i]) {
                int pos = atomicAdd(perm_counter, 1);
                permutation[pos] = i;
            }
        }

        GPU_KERNEL void add_dead_particles(ElectronDataPtrs data, size_t* permutation, 
            int* perm_counter, size_t max) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= max) return;

            if (!data.alive[i]) {
                int pos = atomicAdd(perm_counter, 1);
                permutation[pos] = i;
            }
        }

        // Debugger function, checks permutation array
        // Checks each index appears exactly once
        GPU_KERNEL void check_permutation(const size_t* array, int* histogram, size_t length) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= length) return;

            size_t val = array[i];
            if (val < length) {
                atomicAdd(&histogram[val], 1);
            }
        }

        // Calls the debugger function and does some printout
        GPU_HOST inline void checkPermutation(const size_t* d_array, size_t length, int rank) {
            
            int* d_histogram = static_cast<int*>(GPU_MALLOC(length * sizeof(int)));
            GPU_MEMSET(d_histogram, 0, length * sizeof(int));
  
            auto cfg = make_launch_1d(length);
            GPU_LAUNCH_KERNEL(check_permutation, cfg.grid, cfg.block, cfg.shmem, 0, 
                d_array, d_histogram, length);
            GPU_DEVICE_SYNCHRONIZE();

            std::vector<int> h_histogram(length);
            GPU_MEMCPY_D2H_ASYNC(h_histogram.data(), d_histogram, sizeof(int) * length);

            bool valid = true;
            for (size_t i = 0; i < length; i++) {
                if (h_histogram[i] != 1) {
                    std::cerr << "Value " << i << " appears " << h_histogram[i] << " times.\n";
                    valid = false;
                }
            }

            if (valid && Verbosity::chatty) {
                printf("Permutation array on rank %d is valid. \n", rank);
            }

            GPU_FREE(d_histogram);
        }

        // Create the permutation array
        GPU_HOST inline size_t* build (ElectronDataPtrs& data, Cell* cells, int ncell, 
            size_t max, int rank, size_t n) {

            auto cfg = make_launch_1d(ncell);

            // Total number of particles to resample across cells
            // need this to alloc the selected indices array
            size_t n_to_resample = 0; 
            #pragma omp parallel for reduction(+:n_to_resample)
            for (int i = 0; i < ncell; i++) {
                n_to_resample += cells[i].count;
            }

            if (Verbosity::chatty) printf("Rank %d got a total of %zu particles to resample and max is %zu! \n", rank, n_to_resample, max);

            // Alloc permutation array
            size_t* d_permutation = static_cast<size_t*>(GPU_MALLOC_MANAGED(max * sizeof(size_t)));
            GPU_MEMSET(d_permutation, 0, max * sizeof(size_t));

            // A flag per particle, is it in a selected sell
            bool* d_is_selected = static_cast<bool*>(GPU_MALLOC(max * sizeof(bool)));
            GPU_MEMSET(d_is_selected, 0, max * sizeof(bool));

            // Counter with current position in permutation array
            int* d_perm_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
            GPU_MEMSET(d_perm_counter, 0, sizeof(int));

            size_t counter = 0;
            // For each cell: add its particles into the permutation array
            for (int i = 0; i < ncell; i++) {
                unsigned int blocks = (cells[i].count + cfg.block.x - 1) / cfg.block.x;
                GPU_LAUNCH_KERNEL(add_cell_particles, blocks, cfg.block, cfg.shmem, 0, cells[i], d_permutation, 
                    d_is_selected, d_perm_counter);
                cells[i].start = counter; 
                counter += cells[i].count;
                cells[i].stop = counter;
            }

            // Then add the non-cell live particles
            cfg = make_launch_1d(max);
            GPU_LAUNCH_KERNEL(add_alive_non_cell_particles, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, d_permutation, d_is_selected, d_perm_counter, max);

            // Then add the dead particles (at end of array)
            cfg = make_launch_1d(max);
            GPU_LAUNCH_KERNEL(add_dead_particles, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, d_permutation, d_perm_counter, max);

            GPU_DEVICE_SYNCHRONIZE();

            // Debug checks
            if (Verbosity::debug) checkPermutation(d_permutation, max, rank);

            if (Verbosity::debug && Verbosity::chatty) {
                for (int i = 0; i < max; i++) {
                    printf("Rank %d permut: [%d, %zu] \n", rank, i, d_permutation[i]);
                }
            }

            // Cleanup
            GPU_FREE(d_is_selected);
            GPU_FREE(d_perm_counter);

            return d_permutation;

            
        }
    }

    namespace EnergySort {

        GPU_HOST inline void makeCellData(ElectronDataPtrs& data, Cell* local_selected_cells, 
            int local_ncell, size_t n, size_t max, int rank) {

            if (Verbosity::chatty) printf("Making permutation on rank %d...\n", rank);

            
            size_t* d_permutation = Permutation::build(data, local_selected_cells, local_ncell, 
                max, rank, n);

            // Now chunk fields
            ShuffleFields::chunkFields(data, d_permutation, max);
            GPU_DEVICE_SYNCHRONIZE();

            // Fields are reordered, we don't need permutation anymore
            GPU_FREE(d_permutation);

        }

        GPU_KERNEL void make_energy(ElectronDataPtrs data, size_t n, float* energy) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            
            if (i >= n) return;

            energy[i] = v2en(data.vx[i], data.vy[i], data.vz[i]) / constants::electron_volt;

        }

        // Creates the array of energies for sorting
        GPU_HOST inline float* makeEnergyArray(ElectronDataPtrs data, size_t n) {

            float* d_energy = nullptr; 
            if (n > 0) {
                d_energy = static_cast<float*>(GPU_MALLOC_MANAGED(n * sizeof(float)));
            }
            
            auto cfg = make_launch_1d(n);
            GPU_LAUNCH_KERNEL(make_energy, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, n, d_energy);

            return d_energy;
        }


        GPU_HOST inline Cell* sortTwice(ElectronDataPtrs& data, size_t* n, size_t max, int master, int rank, 
            int size, size_t global_pop, int& local_ncell) {

            // Returns a MANAGED MEMORY POINTER to the cells chosen for resampling
            // on THIS RANK ONLY
            Cell* local_selected_cells = Cells::select(data, n, master, rank, size, global_pop, local_ncell);

            if (local_ncell < 1) return local_selected_cells;
            
            // A little debug print
            if (Verbosity::chatty) ResamplePrint::cells(local_selected_cells, local_ncell, rank, *n);
        
            // Order data in arrays according to cells
            makeCellData(data, local_selected_cells, local_ncell, *n, max, rank);

            float* energy = makeEnergyArray(data, *n);

            // Sorts the arrays in order of energy within cells
            // rank local
            // frees energy after use
            Sort::sortCellsByEnergy(local_selected_cells, local_ncell, energy, data); 

            if (Verbosity::chatty) printf("Rank %d sorted %d cells with population %zu! \n", rank, local_ncell, *n);

            // printout
            if (Verbosity::chatty && rank == 0) ResamplePrint::cell_energy(data, local_selected_cells, local_ncell); 

            return local_selected_cells;
            

        }

    }

    namespace Merge {

        // Preserves momentum but NOT energy
        GPU_DEVICE inline void velocityMomentumPreserving (ElectronDataPtrs data, size_t keep, size_t remove) {

            uint64_t w1 = data.weight[keep];
            uint64_t w2 = data.weight[remove];

            data.vx[keep] = weightedMean(data.vx[keep], data.vx[remove], w1, w2);
            data.vy[keep] = weightedMean(data.vy[keep], data.vy[remove], w1, w2);
            data.vz[keep] = weightedMean(data.vz[keep], data.vz[remove], w1, w2);
        }

        // Preserves energy but NOT momentum
        GPU_DEVICE inline void velocityEnergyPreserving (ElectronDataPtrs data, size_t keep, size_t remove) {

            uint64_t w1 = data.weight[keep];
            uint64_t w2 = data.weight[remove];

            // --- Energy-preserving velocity merge ---
            double vx1 = data.vx[keep], vy1 = data.vy[keep], vz1 = data.vz[keep];
            double vx2 = data.vx[remove], vy2 = data.vy[remove], vz2 = data.vz[remove];

            // Compute kinetic energies (in eV)
            double e1 = v2en(vx1, vy1, vz1) / constants::electron_volt;
            double e2 = v2en(vx2, vy2, vz2) / constants::electron_volt;

            // Weighted average velocity
            double vx_avg = (w1 * vx1 + w2 * vx2) / (w1 + w2);
            double vy_avg = (w1 * vy1 + w2 * vy2) / (w1 + w2);
            double vz_avg = (w1 * vz1 + w2 * vz2) / (w1 + w2);

            // Target energy
            double e_target = (w1 * e1 + w2 * e2) / (w1 + w2);

            // Current energy of averaged velocity
            // Use relativistic energy calculation
            double v_avg_sq = vx_avg * vx_avg + vy_avg * vy_avg + vz_avg * vz_avg;
            double mcsquared = constants::electron_mass * constants::speed_of_light2;
            double e_current = (mcsquared / sqrt(1 - (v_avg_sq / constants::speed_of_light2))) - mcsquared;
            e_current /= constants::electron_volt;

            // Rescale to match target energy
            if (e_current > 0.0) {
                double scale = sqrt(e_target / e_current);
                data.vx[keep] = vx_avg * scale;
                data.vy[keep] = vy_avg * scale;
                data.vz[keep] = vz_avg * scale;
            } else {
                // If current energy is zero, just keep the average
                data.vx[keep] = vx_avg;
                data.vy[keep] = vy_avg;
                data.vz[keep] = vz_avg;
            }


        }


        GPU_DEVICE inline void mergeWeighted(ElectronDataPtrs data, size_t keep, size_t remove) {
            uint64_t w1 = data.weight[keep];
            uint64_t w2 = data.weight[remove];

            assert(keep >= 0 && "Index of the particle to keep is invalid!!");
            assert(remove >= 0 && "Index of the particle to remove is invalid!!");

            double x = data.x[keep];
            double y = data.y[keep];
            double z = data.z[keep];

            double Ex = data.Ex[keep];
            double Ey = data.Ey[keep];
            double Ez = data.Ez[keep];

            double vx = data.vx[keep];
            double vy = data.vy[keep];
            double vz = data.vz[keep];

            // Weighted average of position
            data.x[keep] = weightedMean(data.x[keep], data.x[remove], w1, w2);
            data.y[keep] = weightedMean(data.y[keep], data.y[remove], w1, w2);
            data.z[keep] = weightedMean(data.z[keep], data.z[remove], w1, w2);

            // Gets new velocity parameters from a chosen scheme
            velocityMomentumPreserving(data, keep, remove);
        
            // Weighted average of electric field
            data.Ex[keep] = weightedMean(data.Ex[keep], data.Ex[remove], w1, w2);
            data.Ey[keep] = weightedMean(data.Ey[keep], data.Ey[remove], w1, w2);
            data.Ez[keep] = weightedMean(data.Ez[keep], data.Ez[remove], w1, w2);

            data.alive[keep] = true;
            data.weight[keep] += w2;

            data.kill(remove);

            // Just for safety
            assert(data.vx[keep] < constants::speed_of_light);
            assert(data.vy[keep] < constants::speed_of_light);
            assert(data.vz[keep] < constants::speed_of_light);

        }


        GPU_KERNEL void merge_from_data(ElectronDataPtrs data, size_t start, size_t stop) {
            size_t pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
            size_t total_pairs = (stop - start) / 2;

            if (pair_idx < total_pairs) {

                // It does NOT matter which particle is kept and which removed
                // We calculate a weighted mean of their data
                size_t keep = start + 2 * pair_idx;
                size_t remove = keep + 1;

                double dist = magnitude((data.x[keep] - data.x[remove]), (data.y[keep] - data.y[remove]), (data.z[keep] - data.z[remove]));

                // Call merge function on the pair
                if (dist < InitConditions::cell_dx/2) mergeWeighted(data, keep, remove);

            }
        }


        // Creates stream pool to distribute cells and particles within cells in a 2D manner
        GPU_HOST inline void reweightCells(ElectronDataPtrs data, Cell* cells, int ncell) {
            
            const int n_streams = 32; // Tunable: 8–32 is usually safe

            Stream streams[n_streams];

            // Create a fixed number of streams
            for (int i = 0; i < n_streams; i++) {
                streams[i] = GPU_MAKE_STREAM();
            }

            // Launch kernels in round-robin fashion across streams
            for (int c = 0; c < ncell; c++) {
                size_t start = cells[c].start;
                size_t stop = cells[c].stop;
                size_t population = cells[c].count;
                size_t total_pairs = (stop - start) / 2;

                int stream_id = c % n_streams;
                auto cfg = make_launch_1d(total_pairs);
                GPU_LAUNCH_KERNEL(merge_from_data, cfg.grid, cfg.block, cfg.shmem, 
                    streams[stream_id], data, start, stop);
               
            }

            // Synchronize and destroy streams
            for (int i = 0; i < n_streams; i++) {
                GPU_STREAM_SYNCHRONIZE(streams[i]);
                GPU_DESTROY_STREAM(streams[i]);
            }

        }

    }

    namespace Population {
        
        GPU_KERNEL void count_alive(ElectronDataPtrs local_data, size_t* count, size_t max) {
            
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= max) return;  

            if (local_data.alive[i]) GPU_ATOMIC_ADD_SIZE_T(count, 1);
        }

        // Returns an updated *n
        GPU_HOST inline size_t countLiveParticles(const ElectronDataPtrs& data, size_t* n, size_t max) {
            
            size_t* d_result = static_cast<size_t*>(GPU_MALLOC(sizeof(size_t)));
            GPU_MEMSET(d_result, 0, sizeof(size_t));
            size_t h_result = 0;

            auto cfg = make_launch_1d(max);
            GPU_LAUNCH_KERNEL(count_alive, cfg.grid, cfg.block, cfg.shmem, 0, 
                data, d_result, max);
            
            GPU_MEMCPY_D2H_ASYNC(&h_result, d_result, sizeof(size_t));
            GPU_DEVICE_SYNCHRONIZE();

            GPU_FREE(d_result);

            return h_result;
        }
    }

    namespace Free {
    
        // Frees mem for the cells' particle index array 
        // Once the central array is rearranged, we don't need this anymore
        // But we still need start and stop!
        // Assumes managed memory or device ptr! 
        GPU_HOST inline void indices(Cell* cells, int ncell, int rank) {
            
            for (int i = 0; i < ncell; i++) {
                GPU_FREE(cells[i].particle_indices);
            }

            if (Verbosity::chatty) printf("Freed particle index arrays on rank %d! \n", rank);

        }

        // Frees the outside cell structure
        GPU_HOST inline void cells(Cell* cells, int& ncell, int rank) {

            GPU_FREE(cells);
            ncell = -1;

        }

    }

    // ALSO UPDATES N
    GPU_HOST inline void moveDead (ElectronDataPtrs& data, size_t* n, size_t max) {
        
        int rank, num_ranks;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);  MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

        // Shuffles killed particles to the end of the array
        Shuffle::moveZombies(data, n, max);

        MPI_Barrier(MPI_COMM_WORLD);

        // Get new population count
        size_t final_n = Population::countLiveParticles(data, n, max);

        MPI_Barrier(MPI_COMM_WORLD);

        *n = final_n;
        GPU_DEVICE_SYNCHRONIZE();   // just for safety; n lives in managed memory
        MPI_Barrier(MPI_COMM_WORLD);
    
    }




    GPU_HOST inline void driver(ElectronDataPtrs& data, size_t* n, 
        size_t max, size_t global_pop, int master, int adaptive = true) {
        
        int rank, num_ranks;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);

        moveDead(data, n, max);

        MPI_Barrier(MPI_COMM_WORLD);

        size_t n_before = globalCount(n);

        // if each device has < X particles there is NO POINT 
        // in resampling
        // This will just cause insufficient work
        if (n_before < (num_ranks * 1.e+5)) return;

        // Assign particles to the correct gpu
        if (num_ranks > 1) Collect::distribute(data, n, max, adaptive);

        MPI_Barrier(MPI_COMM_WORLD);

        if (Verbosity::chatty) printf("Redistributed particles! Rank %d now owns %zu. \n", rank, *n);

        GPU_DEVICE_SYNCHRONIZE();
        MPI_Barrier(MPI_COMM_WORLD);

        // We have moved particles between devices and should now clean up
        moveDead(data, n, max);

        // This is optional, can be disabled for performance
        // ResamplePrint::checker(data, max, rank);
        
        // Number of cells to distribute 
        // ON THIS RANK
        int ncell;

        // Sort particles in spatial cells and then by energy
        // Returns the array of cells, so we know which to group by
        Cell* cells = EnergySort::sortTwice(data, n, max, master, rank, num_ranks, global_pop, ncell);

        // Cell's particle indices are no longer needed
        Free::indices(cells, ncell, rank);

        // Reweights particles two-by-two in the cells
        if (*n > partitions::min_particles) Merge::reweightCells(data, cells, ncell);

        // We have killed particles and should now clean up
        moveDead(data, n, max);

        size_t n_after = globalCount(n);

        if (rank == master) printf("Resampling removed %zu particles. Initial population was %zu and new population is %zu! \n", 
            n_before - n_after, n_before, n_after);

        // Clean up memory
        Free::cells(cells, ncell, rank);
        GPU_DEVICE_SYNCHRONIZE();
        MPI_Barrier(MPI_COMM_WORLD);

    }

}