#pragma once 
#include "../backend.hpp"
#include "cell.hpp"
#include "verbosity.hpp"

// The resampling heuristic described in Chanrion & Neubert et al, 2007
namespace ChanrionNeubert {
    
    GPU_HOST GPU_DEVICE double calculateDensity (uint64_t weight) {

        double rho = weight / (InitConditions::cell_dx * 
            InitConditions::cell_dy * InitConditions::cell_dz);

        return rho;
    }

    GPU_HOST void findMaxDensity(vector<uint64_t>& local_cell_weights,
                        double& local_max_density, int& cell_id) {

        // First pass: find max density
        #pragma omp parallel for reduction(max:local_max_density)
        for (size_t i = 0; i < local_cell_weights.size(); i++) {
            double density = calculateDensity(local_cell_weights[i]);
            if (density > local_max_density) {
                local_max_density = density;
            }
        }

        // Second pass: find index of max density
        #pragma omp parallel for
        for (size_t i = 0; i < local_cell_weights.size(); i++) {
            double density = calculateDensity(local_cell_weights[i]);
            if (density == local_max_density) {
                #pragma omp critical
                {
                    cell_id = i;
                }
            }
        }
    }


    GPU_HOST double getMaxDensity (int rank, vector<int> local_cell_counts, 
        vector<uint64_t> local_cell_weights) {

        // Compute local max density and its cell
        int max_pop_index = -1;
        double density; 
        double local_max_density = 0;
        int cell_id = 0;
        
        findMaxDensity(local_cell_weights, local_max_density, cell_id);

        double max_density = 0;
        MPI_Allreduce(&local_max_density, &max_density, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        int owner_rank = -1;
        bool is_owner = false;

        if (local_max_density == max_density) {
            owner_rank = rank;
        }

        MPI_Allreduce(MPI_IN_PLACE, &owner_rank, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        if (Verbosity::chatty) ResamplePrint::density(rank, owner_rank, cell_id, local_max_density, 
            max_density, local_cell_counts, local_cell_weights);


        return max_density;
    }

    // The logarithm in sect. 2.10 of Chanrion & Neubert 2007 
    GPU_HOST GPU_DEVICE uint64_t calculateFillFactor (double rho, double rho_max) {

        double inner = (1.e+5 - 10.) * ( (rho / rho_max) ) + 10;

        return static_cast<uint64_t>(log10(inner));
    }

    // OMP HERE!!!
    GPU_HOST uint64_t getTotalFill (double rho_max, vector<uint64_t> local_cell_weights) {

        uint64_t rank_local_fill = 0;

        for (size_t i = 0; i < local_cell_weights.size(); i++) {

            rank_local_fill += calculateFillFactor(calculateDensity(local_cell_weights[i]), rho_max);

        }

        uint64_t global_total_fill = 0; 

        MPI_Allreduce(&rank_local_fill, &global_total_fill, 1, MPI_UINT64_T, MPI_SUM, 
            MPI_COMM_WORLD);

        return global_total_fill;
        
    }

    GPU_DEVICE size_t calculateCellCapacity (uint64_t global_total_fill, double rho_max, 
        uint64_t cell_weight, int cell_count, int numranks) {
    

        size_t capacity = 1;

        if (cell_count > 0) {

            double rho = calculateDensity(cell_weight);
            capacity = partitions::max_particles * numranks * calculateFillFactor(rho, rho_max) / global_total_fill;
        }
        return capacity;
    }

    GPU_DEVICE bool sufficientCapacity(size_t count, size_t cell_capacity) {

        if (count > 0.75 * cell_capacity && count > 10) return true;

        return false;

    }


    // ONLY want the id of the cell and its count
    // We use this to allocate array for particle indices!
    GPU_KERNEL void select_cells_to_resample(const int* counts, 
        CellDevice* selected_cells, int* counter, int ncells, 
        uint64_t total_fill_factor, double rho_max, const uint64_t* weights, 
        int numranks) {

        int i = blockIdx.x * blockDim.x + threadIdx.x;

        if (i < ncells) {

            size_t cell_capacity = calculateCellCapacity(total_fill_factor, rho_max, weights[i], 
                counts[i], numranks);

            if (sufficientCapacity(counts[i], cell_capacity)) {
                int idx = atomicAdd(counter, 1);
                selected_cells[idx].id = i;
                selected_cells[idx].count = counts[i];
            }

        }
    }

    GPU_HOST void selectCellsToResample(const vector<int>& local_cell_counts, 
        const vector<uint64_t>& local_cell_weights, vector<Cell>& cells_to_resample, 
        int rank) {
        int ncells = local_cell_counts.size();

        int size; MPI_Comm_size(MPI_COMM_WORLD, &size);

        // Counts of the cells ON THIS RANK
        int* d_local_counts = static_cast<int*>(GPU_MALLOC(ncells * sizeof(int)));
        GPU_MEMCPY_H2D_ASYNC(d_local_counts, local_cell_counts.data(), ncells * sizeof(int));

        // Selected cells ON THIS RANK
        CellDevice* d_selected_cells = static_cast<CellDevice*>(GPU_MALLOC(ncells * sizeof(CellDevice)));   // worst case
        // No data yet, just alloc

        // Tracks how many cells are resampled; used to allocate correct space
        int* d_counter = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_counter, 0, sizeof(int));

        // Cell weights ON THIS RANK
        uint64_t* d_local_weights = static_cast<uint64_t*>(GPU_MALLOC(ncells * sizeof(uint64_t)));
        GPU_MEMCPY_H2D_ASYNC(d_local_weights, local_cell_weights.data(), ncells * sizeof(uint64_t));

        // Max density ACROSS RANKS
        double max_density = getMaxDensity(rank, local_cell_counts, local_cell_weights);
        if (rank == 0 && Verbosity::chatty) printf("Got max density %g \n", max_density);

        // The summed logarithm in sect. 2.10 in Chanrion & Neubert 2007
        // ACROSS RANKS
        uint64_t total_fill_factor = getTotalFill(max_density, local_cell_weights);

        // Launch kernel
        auto cfg = make_launch_1d(ncells);
        GPU_LAUNCH_KERNEL(select_cells_to_resample, cfg.grid, cfg.block, cfg.shmem, 0, 
            d_local_counts, d_selected_cells, d_counter, ncells, 
            total_fill_factor, max_density, d_local_weights, size);
        GPU_DEVICE_SYNCHRONIZE();

        // Copy results back
        int h_counter = 0;
        GPU_MEMCPY_D2H_ASYNC(&h_counter, d_counter, sizeof(int));

        vector<CellDevice> selected_cells_device(h_counter);
        GPU_MEMCPY_D2H_ASYNC(selected_cells_device.data(), d_selected_cells, h_counter * sizeof(CellDevice));

        // Convert to host-side Cell structs
        cells_to_resample.resize(h_counter);
        #pragma omp parallel for
        for (int i = 0; i < h_counter; i++) {
            cells_to_resample[i].id = selected_cells_device[i].id;
            cells_to_resample[i].count = selected_cells_device[i].count;
            cells_to_resample[i].weight = local_cell_weights[selected_cells_device[i].id];
            // particle_indices and write_index will be filled later
        }

        // Cleanup
        GPU_FREE(d_local_counts);
        GPU_FREE(d_selected_cells);
        GPU_FREE(d_local_weights);
        GPU_FREE(d_counter);
  
    }
}