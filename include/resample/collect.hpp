#pragma once

#include <mpi.h>
#include "../electron.hpp"
#include "../init_conditions.hpp"
#include "../backend.hpp"
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <algorithm>
#include <cstdio>
#include <cinttypes>
#include <cstdint>

using namespace std; 

namespace Collect {

    namespace Debugging {

        // Gathers per-rank send_counts  and
        // per-rank recv_counts, prints matrices, and checks consistency:
        //   Send[r][c] should equal Recv[c][r]
        inline void gather_and_dump_counts(size_t* send_counts,
                                        vector<size_t>& recv_counts,
                                        int num_ranks, int rank, int root,
                                        MPI_Datatype MPI_SIZE_T) {
            
            // for safety
            GPU_MEM_PREFETCH_ASYNC((void*)send_counts, sizeof(size_t) * (size_t)num_ranks, GPUDevice::CPU);
        
            // Alloc receive buffers on root
            vector<size_t> gathered_send;
            vector<size_t> gathered_recv;
            if (rank == root) {
                gathered_send.resize((size_t)num_ranks * (size_t)num_ranks, 0);
                gathered_recv.resize((size_t)num_ranks * (size_t)num_ranks, 0);
            }

            // Gather send counts
            MPI_Gather(send_counts, num_ranks, MPI_SIZE_T,
                    (rank == root ? gathered_send.data() : nullptr), num_ranks, MPI_SIZE_T,
                    root, MPI_COMM_WORLD);

            // Gather recv counts
            MPI_Gather(recv_counts.data(), num_ranks, MPI_SIZE_T,
                    (rank == root ? gathered_recv.data() : nullptr), num_ranks, MPI_SIZE_T,
                    root, MPI_COMM_WORLD);

            if (rank == root) {
                auto S = [&](int r, int c) -> size_t {
                    return gathered_send[(size_t)r * (size_t)num_ranks + (size_t)c];
                };
                auto R = [&](int r, int c) -> size_t {
                    return gathered_recv[(size_t)r * (size_t)num_ranks + (size_t)c];
                };

                fprintf(stderr, "==== SendCounts matrix [rows=source rank, cols=dest rank] ====\n");
                for (int r = 0; r < num_ranks; ++r) {
                    fprintf(stderr, "S[%d]:", r);
                    for (int c = 0; c < num_ranks; ++c) {
                        fprintf(stderr, " %zu", S(r,c));
                    }
                    fprintf(stderr, "\n");
                }

                fprintf(stderr, "==== RecvCounts matrix [rows=dest rank, cols=source rank] ====\n");
                for (int dst = 0; dst < num_ranks; ++dst) {
                    fprintf(stderr, "R[%d]:", dst);
                    for (int src = 0; src < num_ranks; ++src) {
                        fprintf(stderr, " %zu", R(dst,src));
                    }
                    fprintf(stderr, "\n");
                }

                // Check: S[r][c] == R[c][r]
                bool ok = true;
                for (int r = 0; r < num_ranks; ++r) {
                    for (int c = 0; c < num_ranks; ++c) {
                        if (S(r,c) != R(c,r)) {
                            fprintf(stderr,
                                "MISMATCH: SendCounts[%d][%d]=%zu != RecvCounts[%d][%d]=%zu\n",
                                r, c, S(r,c), c, r, R(c,r));
                            ok = false;
                        }
                    }
                }
                if (!ok) {
                    fprintf(stderr, "ERROR: Send/Recv count matrices are inconsistent!\n");
                    MPI_Abort(MPI_COMM_WORLD, 1001);
                }
                fflush(stderr);
            }

            MPI_Barrier(MPI_COMM_WORLD);
        }

        // Gathers starts (per rank array of length num_ranks) and 
        // (append_base, recv_total, max), prints them, and validates
        //   1) For each rank R and source src != R:
        //         starts[R][src] + recv_counts[R][src] <= max[R]
        //   2) Cursor progression excluding self matches: cursor starts at append_base[R]
        //      and advances by recv_counts[R][src] only when src != R.
        //   3) append_base[R] + sum_{src!=R} recv_counts[R][src] == recv_total[R]
        inline void gather_and_dump_starts_and_capacity(vector<size_t>& starts,
                                                        vector<size_t>& recv_counts, // local row for this rank
                                                        size_t append_base, size_t recv_total, size_t max_capacity,
                                                        int num_ranks, int rank, int root,
                                                        MPI_Datatype MPI_SIZE_T) {
            // Gather starts
            vector<size_t> gathered_starts;
            if (rank == root) {
                gathered_starts.resize((size_t)num_ranks * (size_t)num_ranks, 0);
            }
            MPI_Gather(starts.data(), num_ranks, MPI_SIZE_T,
                    (rank == root ? gathered_starts.data() : nullptr), num_ranks, MPI_SIZE_T,
                    root, MPI_COMM_WORLD);

            // Gather recv_counts again here 
            vector<size_t> gathered_recv;
            if (rank == root) {
                gathered_recv.resize((size_t)num_ranks * (size_t)num_ranks, 0);
            }
            MPI_Gather(recv_counts.data(), num_ranks, MPI_SIZE_T,
                    (rank == root ? gathered_recv.data() : nullptr), num_ranks, MPI_SIZE_T,
                    root, MPI_COMM_WORLD);

            // Gather [append_base, recv_total, max] as 3 * size_t per rank
            size_t local_meta[3] = { append_base, recv_total, max_capacity };
            vector<size_t> gathered_meta; // length = num_ranks * 3
            if (rank == root) {
                gathered_meta.resize((size_t)num_ranks * 3, 0);
            }
            MPI_Gather(local_meta, 3, MPI_SIZE_T,
                    (rank == root ? gathered_meta.data() : nullptr), 3, MPI_SIZE_T,
                    root, MPI_COMM_WORLD);

            if (rank == root) {
                auto ST = [&](int r, int src) -> size_t {
                    return gathered_starts[(size_t)r * (size_t)num_ranks + (size_t)src];
                };
                auto RC = [&](int r, int src) -> size_t {
                    return gathered_recv[(size_t)r * (size_t)num_ranks + (size_t)src];
                };
                auto META = [&](int r, int k) -> size_t { // 0=append_base,1=recv_total,2=max
                    return gathered_meta[(size_t)r * 3 + (size_t)k];
                };

                fprintf(stderr, "==== starts & capacity (per destination rank) ====\n");
                for (int dst = 0; dst < num_ranks; ++dst) {
                    const size_t ab   = META(dst, 0);
                    const size_t rtot = META(dst, 1);
                    const size_t mcap = META(dst, 2);

                    fprintf(stderr, "Rank %d: append_base=%zu recv_total=%zu max=%zu\n",
                                dst, ab, rtot, mcap);

                    fprintf(stderr, "  starts[%d][:] =", dst);
                    for (int src = 0; src < num_ranks; ++src) {
                        fprintf(stderr, " %zu", ST(dst, src));
                    }
                    fprintf(stderr, "\n");

                    fprintf(stderr, "  recv_counts[%d][:] =", dst);
                    size_t sum_recv = 0;
                    for (int src = 0; src < num_ranks; ++src) {
                        fprintf(stderr, " %zu", RC(dst, src));
                        if (src != dst) sum_recv += RC(dst, src);
                    }
                    fprintf(stderr, "  (sum_excl_self=%zu)\n", sum_recv);

                    // 1) Capacity check per (dst, src != dst)
                    bool cap_ok = true;
                    for (int src = 0; src < num_ranks; ++src) {
                        if (src == dst) continue;
                        const size_t st = ST(dst, src);
                        const size_t rc = RC(dst, src);
                        if (st + rc > mcap) {
                            fprintf(stderr,
                                "  CAPACITY VIOLATION: dst=%d src=%d: start=%zu count=%zu max=%zu\n",
                                dst, src, st, rc, mcap);
                            cap_ok = false;
                        }
                    }

                    // 2) Cursor progression (exclude self)
                    bool cursor_ok = true;
                    size_t cursor = ab;
                    for (int src = 0; src < num_ranks; ++src) {
                        const size_t st = ST(dst, src);
                        if (st != cursor) {
                            // Allowed exception: for src==dst, we did not advance cursor, but we still assign starts[src]=cursor.
                            if (src != dst) {
                                fprintf(stderr,
                                    "  CURSOR MISMATCH: dst=%d src=%d: expected %zu, got %zu\n",
                                    dst, src, cursor, st);
                                cursor_ok = false;
                            }
                        }
                        if (src != dst) cursor += RC(dst, src);
                    }

                    // 3) Sum of non-self recv equals recv_total
                    const bool rtot_ok = (sum_recv == rtot);
                    if (!cap_ok || !cursor_ok || !rtot_ok) {
                        fprintf(stderr,
                            "  VALIDATION FAILED for rank %d: cap_ok=%d cursor_ok=%d recv_total_ok=%d\n",
                            dst, (int)cap_ok, (int)cursor_ok, (int)rtot_ok);
                        MPI_Abort(MPI_COMM_WORLD, 1002);
                    }
                }
                fflush(stderr);
            }

            MPI_Barrier(MPI_COMM_WORLD);
        }

        // Handy four later dumps
        struct SendFieldInfo {
            const char* name;
            const void* base_ptr;
            int mpi_type_size;
            size_t elem_size;
        };

        
        struct Packed {
            uintptr_t base_x, base_y, base_z;
            uintptr_t base_vx, base_vy, base_vz;
            uintptr_t base_Ex, base_Ey, base_Ez;
            uintptr_t base_rt, base_weight, base_alive;
            size_t count; 
        };

        inline void gather_and_dump_send_buffers(
            ElectronDataPtrs* send_buffers, size_t* send_counts,      
            int num_ranks, int rank, int root,
            int mpi_sz_double, int mpi_sz_u64, int mpi_sz_bool) {
          
            // prefetch for safety
            GPU_MEM_PREFETCH_ASYNC((void*)send_buffers, sizeof(ElectronDataPtrs) * (size_t)num_ranks, GPUDevice::CPU);
            GPU_MEM_PREFETCH_ASYNC((void*)send_counts, sizeof(size_t) * (size_t)num_ranks, GPUDevice::CPU);
            GPU_DEVICE_SYNCHRONIZE();

            vector<Packed> local(num_ranks);
            for (int dst = 0; dst < num_ranks; ++dst) {
                const auto& sb = send_buffers[dst];
                local[dst].base_x      = (uintptr_t)sb.x;
                local[dst].base_y      = (uintptr_t)sb.y;
                local[dst].base_z      = (uintptr_t)sb.z;
                local[dst].base_vx     = (uintptr_t)sb.vx;
                local[dst].base_vy     = (uintptr_t)sb.vy;
                local[dst].base_vz     = (uintptr_t)sb.vz;
                local[dst].base_Ex     = (uintptr_t)sb.Ex;
                local[dst].base_Ey     = (uintptr_t)sb.Ey;
                local[dst].base_Ez     = (uintptr_t)sb.Ez;
                local[dst].base_rt     = (uintptr_t)sb.remaining_time;
                local[dst].base_weight = (uintptr_t)sb.weight;
                local[dst].base_alive  = (uintptr_t)sb.alive;
                local[dst].count       = send_counts[dst];
            }

            // Gather to root
            vector<Packed> gathered; // length = num_ranks * num_ranks (row = source rank, col = dst)
            if (rank == root) gathered.resize((size_t)num_ranks * (size_t)num_ranks);
            MPI_Gather(local.data(), (int)(num_ranks * sizeof(Packed)), MPI_BYTE,
                    (rank == root ? gathered.data() : nullptr), (int)(num_ranks * sizeof(Packed)), MPI_BYTE,
                    root, MPI_COMM_WORLD);

            if (rank == root) {
                auto SRC_DST = [&](int src, int dst) -> const Packed& {
                    return gathered[(size_t)src * (size_t)num_ranks + (size_t)dst];
                };

                fprintf(stderr, "==== Send buffer bases & byte ranges (by source rank, per destination) ====\n");
                for (int src = 0; src < num_ranks; ++src) {
                    fprintf(stderr, "Source rank %d:\n", src);
                    for (int dst = 0; dst < num_ranks; ++dst) {
                        const auto& p = SRC_DST(src, dst);
                        if (p.count == 0 || src == dst) continue;

                        const struct {
                            const char* name; uintptr_t base; int tsz;
                        } fields[] = {
                            {"x", p.base_x, mpi_sz_double},
                            {"y", p.base_y, mpi_sz_double},
                            {"z", p.base_z, mpi_sz_double},
                            {"vx", p.base_vx, mpi_sz_double},
                            {"vy", p.base_vy, mpi_sz_double},
                            {"vz", p.base_vz, mpi_sz_double},
                            {"Ex", p.base_Ex, mpi_sz_double},
                            {"Ey", p.base_Ey, mpi_sz_double},
                            {"Ez", p.base_Ez, mpi_sz_double},
                            {"remaining_time", p.base_rt, mpi_sz_double},
                            {"weight", p.base_weight, mpi_sz_u64},
                            {"alive", p.base_alive, mpi_sz_bool},
                        };

                        fprintf(stderr, "  -> dst=%d  count=%zu\n", dst, p.count);
                        for (const auto& f : fields) {
                            if (f.base == 0) {
                                // If a field pointer is null while count>0, that's a smoking gun
                                fprintf(stderr, "     Field %-14s base=NULL  [INVALID]\n", f.name);
                                continue;
                            }
                            unsigned __int128 first = (unsigned __int128)f.base;
                            unsigned __int128 last  = (unsigned __int128)f.base + (unsigned __int128)f.tsz * (unsigned __int128)(p.count ? (p.count - 1) : 0);
                            fprintf(stderr, "     Field %-14s base=0x%016" PRIxPTR "  range=[0x%llx .. 0x%llx]\n",
                                        f.name, (uintptr_t)f.base,
                                        (unsigned long long)first, (unsigned long long)last);
                        }
                    }
                }
                fflush(stderr);
            }

            MPI_Barrier(MPI_COMM_WORLD);
        }




    }   // end namespace Debugging



    // Evenly split domain blocks across ranks along x (1D split)
    // Returns half-open ranges [start, end) for each rank.
    GPU_HOST vector<pair<int, int>> evenSplit(int total_blocks, int num_ranks) {
        if (total_blocks <= 0 || num_ranks <= 0) {
            throw invalid_argument("Total blocks and number of ranks must be positive.");
        }

        vector<pair<int, int>> ranges;
        ranges.reserve(num_ranks);

        // Base number of blocks per rank
        const int base = total_blocks / num_ranks;
        // Remainder blocks to distribute one-by-one to the first 'rem' ranks
        const int rem  = total_blocks % num_ranks;

        int current = 0;
        for (int rank = 0; rank < num_ranks; ++rank) {
            const int count = base + (rank < rem ? 1 : 0);
            const int next  = current + count;
            ranges.emplace_back(current, next);
            current = next;
        }

        // Sanity check: ensure full coverage
        if (current != total_blocks) {
            throw runtime_error("evenSplit: internal error, ranges do not sum to total_blocks.");
        }

        return ranges;
    }

    // Split domain into chunks across ranks
    GPU_HOST vector<pair<int, int>> adaptiveSplit(int total_blocks, int num_ranks) {
        if (total_blocks <= 0 || num_ranks <= 0) {
            throw invalid_argument("Total blocks and number of ranks must be positive.");
        }

        if (total_blocks % 2 != 0 || num_ranks % 2 != 0) {
            throw invalid_argument("Total blocks and number of ranks must be even.");
        }

        vector<double> weights(num_ranks);
        int center = num_ranks / 2;

        // Assign weights based on inverse distance from center
        for (int i = 0; i < num_ranks; i++) {
            int dist = abs(i - center + (num_ranks % 2 == 0 ? 0 : 1));
            weights[i] = 1 + dist; //1.0 / (1 + dist);
        }

        // Normalize weights to sum to total_blocks
        double total_weight = accumulate(weights.begin(), weights.end(), 0.0);
        vector<int> block_counts(num_ranks);
        int assigned_blocks = 0;

        for (int i = 0; i < num_ranks; i++) {
            block_counts[i] = floor(weights[i] / total_weight * total_blocks);
            assigned_blocks += block_counts[i];
        }

        // Distribute remaining blocks (due to rounding)
        int remaining = total_blocks - assigned_blocks;
        while (remaining > 0) {
            double max_fraction = -1.0;
            int best_rank = -1;
            for (int i = 0; i < num_ranks; i++) {
                double exact = weights[i] / total_weight * total_blocks;
                double fraction = exact - block_counts[i];
                if (fraction > max_fraction) {
                    max_fraction = fraction;
                    best_rank = i;
                }
            }

            if (best_rank == -1) {
                // Fallback: assign remaining blocks round-robin
                printf("Assigning domain blocks round-robin...\n");
                for (int i = 0; i < num_ranks && remaining > 0; i++) {
                    block_counts[i]++;
                    --remaining;
                }
                break;
            }

            block_counts[best_rank]++;
            remaining--;
        }

        // Build ranges
        vector<pair<int, int>> ranges;
        int current = 0;
        for (int i = 0; i < num_ranks; i++) {
            int next = current + block_counts[i];
            ranges.emplace_back(current, next);
            current = next;
        }

        return ranges;
    }

    GPU_HOST double* decomposeDomain(int rank, int num_ranks, int adaptive = true) {

        // We slice along the x-axis
        int total_blocks = InitConditions::sizex;

        // Block ranges (in gridspace)
        vector<pair<int, int>> block_ranges = adaptiveSplit(total_blocks, num_ranks); 
        if (!adaptive) block_ranges = evenSplit(total_blocks, num_ranks); 
        
        if (rank == 0 && Verbosity::chatty) ResamplePrint::rank_assignments(block_ranges);
        // Block bounds (in physical space)
        vector<double> rank_boundaries(num_ranks + 1);

        // Fill domain bounds
        for (int i = 0; i < num_ranks; i++) {
            // Death by casting but helps fix segfault
            rank_boundaries[i] = block_ranges[i].first * static_cast<double>(static_cast<float>(InitConditions::l_x / InitConditions::cell_x));
        }
        rank_boundaries[num_ranks] = total_blocks * InitConditions::cell_dx; // End of last block

        if (rank == 0 && Verbosity::debug) {

            for (int i = 0; i < block_ranges.size(); i++) {
                cout << "Rank " << i << ": [" << block_ranges[i].first << ", " << block_ranges[i].second << ")\n";
            }

            cout << "Rank " << rank << "block_ranges.size() = " << block_ranges.size() << ", num_ranks = " << num_ranks << endl;


        }

        // Put this info on the device
        double* d_rank_boundaries = static_cast<double*>(GPU_MALLOC((num_ranks + 1) * sizeof(double)));
        GPU_MEMCPY_H2D_ASYNC(d_rank_boundaries, rank_boundaries.data(), (num_ranks + 1) * sizeof(double));

        GPU_DEVICE_SYNCHRONIZE();

        return d_rank_boundaries;

    }

    GPU_HOST void freeMem(ElectronDataPtrs* send_buffers, int num_ranks, size_t* send_counts, 
        int* dest_ranks, size_t* send_offsets) {

        GPU_FREE(dest_ranks);   
        GPU_FREE(send_offsets);

        for (int r = 0; r < num_ranks; r++) {
            if (send_counts[r] == 0) continue;
            GPU_FREE(send_buffers[r].x);
            GPU_FREE(send_buffers[r].y);
            GPU_FREE(send_buffers[r].z);
            GPU_FREE(send_buffers[r].vx);
            GPU_FREE(send_buffers[r].vy);
            GPU_FREE(send_buffers[r].vz);
            GPU_FREE(send_buffers[r].Ex);
            GPU_FREE(send_buffers[r].Ey);
            GPU_FREE(send_buffers[r].Ez);
            GPU_FREE(send_buffers[r].remaining_time);
            GPU_FREE(send_buffers[r].weight);
            GPU_FREE(send_buffers[r].alive);
        
        }

        GPU_FREE(send_buffers);    
        GPU_FREE(send_counts);
 
    }

    // Slicing along x-axis for splitting! 
    GPU_KERNEL void tag_particles_for_migration(ElectronDataPtrs data, 
        int* dest_ranks, size_t n, double* rank_boundaries, int num_ranks) {
        size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        double x = data.x[i];
        double grid_delta = InitConditions::cell_dx;
        int total_blocks = InitConditions::sizex;

        // Reject out-of-domain
        if (x < rank_boundaries[0] || x > rank_boundaries[num_ranks]) {
            dest_ranks[i] = -1;
            return;
        }

        // Binary search over boundaries: [lower, upper), last rank [lower, upper]
        int left = 0, right = num_ranks - 1, dest = num_ranks - 1;
        while (left <= right) {
            int mid = (left + right) / 2;
            double lower = rank_boundaries[mid];
            double upper = rank_boundaries[mid + 1];
            if ((x >= lower) && (mid < num_ranks - 1 ? x < upper : x <= upper)) {
                dest = mid; break;
            } else if (x < lower) {
                right = mid - 1;
            } else {
                left = mid + 1;
            }
        }
        dest_ranks[i] = dest;
    }
    
    // We need counts of how many to move so we can alloc 
    // packing for leavers
    GPU_KERNEL void count_particles_per_rank(int* dest_ranks,
        size_t* send_counts, size_t n, int my_rank) {
        size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        int dest = dest_ranks[i];
        if (dest >= 0 && dest != my_rank) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&send_counts[dest]), 1ULL);
        }
    }

    // Allocs the buffers for sending data
    GPU_HOST void allocateSendBuffers(ElectronDataPtrs*& send_buffers,
                size_t* send_counts, int num_ranks) {

        send_buffers = static_cast<ElectronDataPtrs*>(
            GPU_MALLOC_MANAGED(num_ranks * sizeof(ElectronDataPtrs), "Allocating send buffers!"));
        memset(send_buffers, 0, num_ranks * sizeof(ElectronDataPtrs));

        for (int r = 0; r < num_ranks; r++) {
            size_t count = send_counts[r];
            if (count == 0) continue;   // this rank has none to send

            send_buffers[r].x = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer x."));
            send_buffers[r].y = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer y."));
            send_buffers[r].z = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer z."));
            send_buffers[r].vx = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer vx."));
            send_buffers[r].vy = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer vy."));
            send_buffers[r].vz = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer vz."));
            send_buffers[r].Ex = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer Ex."));
            send_buffers[r].Ey = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer Ey."));
            send_buffers[r].Ez = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer Ez."));
            send_buffers[r].remaining_time = static_cast<double*>(GPU_MALLOC(count * sizeof(double), "Allocating buffer t."));
            send_buffers[r].weight = static_cast<uint64_t*>(GPU_MALLOC(count * sizeof(uint64_t), "Allocating buffer w."));
            send_buffers[r].alive = static_cast<bool*>(GPU_MALLOC(count * sizeof(bool), "Allocating buffer live."));
        }
    }

    // Puts movers into the buffers for sending
    GPU_KERNEL void pack_movers(ElectronDataPtrs src,
        ElectronDataPtrs* send_buffers, int* dest_ranks, size_t* send_offsets,          
        size_t* send_counts, size_t n, int my_rank, int num_ranks,
        int* d_overflow) {

        size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        // Check for valid destination
        int dest = dest_ranks[i];
        if (dest < 0 || dest == my_rank || dest >= num_ranks) return;

        unsigned long long idx =
            atomicAdd(reinterpret_cast<unsigned long long*>(&send_offsets[dest]), 1ULL);

        // Check for reading indices outside those to send
        if ((size_t)idx >= send_counts[dest]) {
            atomicExch(d_overflow, 1);
            return;
        }

        // Put data into sending buffers
        send_buffers[dest].x[idx] = src.x[i];
        send_buffers[dest].y[idx] = src.y[i];
        send_buffers[dest].z[idx] = src.z[i];
        send_buffers[dest].vx[idx] = src.vx[i];
        send_buffers[dest].vy[idx] = src.vy[i];
        send_buffers[dest].vz[idx] = src.vz[i];
        send_buffers[dest].Ex[idx] = src.Ex[i];
        send_buffers[dest].Ey[idx] = src.Ey[i];
        send_buffers[dest].Ez[idx] = src.Ez[i];
        send_buffers[dest].remaining_time[idx] = src.remaining_time[i];
        send_buffers[dest].weight[idx] = src.weight[i];
        send_buffers[dest].alive[idx] = true;
    }


    // Particles leaving must be removed from their arrays
    // We mark them dead here and then shuffle arrays later
    GPU_KERNEL void mark_movers_dead(int* dest_ranks, ElectronDataPtrs data,
        int my_rank, size_t n) {
        size_t i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= n) return;

        int dest = dest_ranks[i];
        if (dest >= 0 && dest != my_rank) {
            data.alive[i] = false;

        }
    }

    // Unique tags for comms
    // So we don't conflict with other comms and tagging
    enum FieldId { X=0, Y, Z, VX, VY, VZ, EX, EY, EZ, REMT, WEIGHT, ALIVE, FIELD_COUNT };
    static const int BASE_TAG = 1000;
    static inline int recv_tag(FieldId f, int src_rank, int num_ranks) {
        return BASE_TAG + (int)f * num_ranks + src_rank;
    }
    static inline int send_tag(FieldId f, int my_rank, int num_ranks) {
        return BASE_TAG + (int)f * num_ranks + my_rank;
    }

    // Get num particles to recv, on host
    GPU_HOST void computeRecvCountsHost(size_t* send_counts,
        vector<size_t>& recv_counts) {
        int num_ranks;
        MPI_Datatype MPI_SIZE_T = mpiSize_t();
        MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
        recv_counts.assign(num_ranks, 0);
        MPI_Alltoall(send_counts, 1, MPI_SIZE_T,
                    recv_counts.data(), 1, MPI_SIZE_T, MPI_COMM_WORLD);
    }

    // Get num recv counts, except my own
    GPU_HOST size_t computeRecvTotalExcludingSelf(vector<size_t>& recv_counts, 
        int rank) {
        size_t total = 0;
        for (int r = 0; r < (int)recv_counts.size(); r++)
            if (r != rank) total += recv_counts[r];
        return total;
    }

    // Calculate first position in the array to append to
    GPU_HOST void computeStarts(vector<size_t>& recv_counts, int num_ranks, 
        int my_rank, size_t append_base, vector<size_t>& starts_out) {

        starts_out.assign(num_ranks, append_base);
        size_t cursor = append_base;

        for (int src = 0; src < num_ranks; src++) {
            starts_out[src] = cursor;
            if (src != my_rank) cursor += recv_counts[src];
        }
    }

    // Checker/debugger
    // Make sure that n + new_particles < max
    // Otherwise we have big problems!!!
    GPU_HOST void verifyStartsWithinMax(vector<size_t>& starts,
        vector<size_t>& recv_counts, int my_rank, size_t max, int num_ranks) {

        for (int src = 0; src < num_ranks; src++) {
            if (src == my_rank) continue;
            if (starts[src] + recv_counts[src] > max) {
                fprintf(stderr, "Rank %d: particles to receive exceeds capacity (src= %d, start=%zu, count=%zu, max=%zu)\n",
                        my_rank, src, starts[src], recv_counts[src], max);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }
    }

    struct HostSendPtrs {
        double *x, *y, *z, *vx, *vy, *vz, *Ex, *Ey, *Ez, *remaining_time;
        uint64_t *weight;
        bool *alive; // or uint8_t*
    };



    // Number of particles per chunk, HARDWARE VARIABLE
    // Too high and we get unintelligible MPI errors
    // Too low and code is slow
    const size_t CHUNK_SIZE = 10000; 

    // Create the receives
    GPU_HOST void postChunkedRecv(void* base_ptr, MPI_Datatype type, int tag, size_t count,
                        int from_rank, size_t start_index, vector<MPI_Request>& requests) {
        size_t offset = 0;
        int type_size;
        MPI_Type_size(type, &type_size);

        while (offset < count) {
            size_t chunk = min(CHUNK_SIZE, count - offset);
            MPI_Request req;
            MPI_Irecv(static_cast<char*>(base_ptr) + (start_index + offset) * type_size,
                    chunk, type, from_rank, tag, MPI_COMM_WORLD, &req);
            requests.push_back(req);
            offset += chunk;
        }
    }

    // Create the sends
    GPU_HOST void postChunkedSend(void* base_ptr, MPI_Datatype type, int tag, size_t count,
                        int to_rank, vector<MPI_Request>& requests) {
        size_t offset = 0;
        int type_size;
        MPI_Type_size(type, &type_size);

        uintptr_t base = (uintptr_t)base_ptr;
        uintptr_t end  = base + (count ? (count - 1) : 0) * (uintptr_t)type_size;

        while (offset < count) {
            size_t chunk = min(CHUNK_SIZE, count - offset);
            uintptr_t addr = base + (uintptr_t)offset * (uintptr_t)type_size;
            uintptr_t addr_last = base + (uintptr_t)(offset + chunk - 1) * (uintptr_t)type_size;

            // Check for safety
            assert(base_ptr != nullptr);
            assert(addr >= base && addr_last <= end);

            MPI_Request req;
            MPI_Isend((void*)addr, (int)chunk, type, to_rank, tag, MPI_COMM_WORLD, &req);
            requests.push_back(req);
            offset += chunk;
        }
    }

    // Does the actual send and receive
    GPU_HOST void transfer(ElectronDataPtrs& data, size_t* n,
        ElectronDataPtrs* send_buffers, size_t* send_counts,
        vector<size_t>& recv_counts, vector<size_t>& starts,
        size_t append_base, size_t recv_total, int rank, int num_ranks, int max) {

        // For the transfers    
        vector<MPI_Request> reqs;
        reqs.reserve((size_t)FIELD_COUNT * 2 * (num_ranks - 1));

        // Start with the receives
        for (int src = 0; src < num_ranks; src++) {

            size_t count = recv_counts[src];
            if (src == rank || count == 0) continue;
            size_t start_index = starts[src];

            assert(starts[src] + recv_counts[src] <= max && "Crash! Resampling mismatch.");

            postChunkedRecv(data.x, MPI_DOUBLE, recv_tag(X, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.y, MPI_DOUBLE, recv_tag(Y, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.z, MPI_DOUBLE, recv_tag(Z, src, num_ranks), count, src, start_index, reqs);
            
            postChunkedRecv(data.vx, MPI_DOUBLE, recv_tag(VX, src, num_ranks), count, src, start_index, reqs);            
            postChunkedRecv(data.vy, MPI_DOUBLE, recv_tag(VY, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.vz, MPI_DOUBLE, recv_tag(VZ, src, num_ranks), count, src, start_index, reqs);
            
            postChunkedRecv(data.Ex, MPI_DOUBLE, recv_tag(EX, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.Ey, MPI_DOUBLE, recv_tag(EY, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.Ez, MPI_DOUBLE, recv_tag(EZ, src, num_ranks), count, src, start_index, reqs);
            
            postChunkedRecv(data.remaining_time, MPI_DOUBLE,
                            recv_tag(REMT, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.weight, MPI_UINT64_T,
                            recv_tag(WEIGHT, src, num_ranks), count, src, start_index, reqs);
            postChunkedRecv(data.alive,  MPI_C_BOOL,
                            recv_tag(ALIVE, src, num_ranks), count, src, start_index, reqs);
        }

        // Now post the sends
        for (int dst = 0; dst < num_ranks; dst++) {

            size_t count = send_counts[dst];
            if (dst == rank || count == 0) continue;

            postChunkedSend(send_buffers[dst].x, MPI_DOUBLE, send_tag(X,  rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].y, MPI_DOUBLE, send_tag(Y,  rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].z, MPI_DOUBLE, send_tag(Z,  rank, num_ranks), count, dst, reqs);

            postChunkedSend(send_buffers[dst].vx, MPI_DOUBLE, send_tag(VX, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].vy, MPI_DOUBLE, send_tag(VY, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].vz, MPI_DOUBLE, send_tag(VZ, rank, num_ranks), count, dst, reqs);

            postChunkedSend(send_buffers[dst].Ex, MPI_DOUBLE, send_tag(EX, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].Ey, MPI_DOUBLE, send_tag(EY, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].Ez, MPI_DOUBLE, send_tag(EZ, rank, num_ranks), count, dst, reqs);

            postChunkedSend(send_buffers[dst].remaining_time, MPI_DOUBLE,
                            send_tag(REMT, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].weight, MPI_UINT64_T,
                            send_tag(WEIGHT, rank, num_ranks), count, dst, reqs);
            postChunkedSend(send_buffers[dst].alive,  MPI_C_BOOL,
                            send_tag(ALIVE, rank, num_ranks), count, dst, reqs);

            
        }

        // Wait for finish
        MPI_Waitall((int)reqs.size(), reqs.data(), MPI_STATUSES_IGNORE);

        // Update particle population: survivors + received
        *n = append_base + recv_total;

    }




    // Driver function
    GPU_HOST void distribute(ElectronDataPtrs& data, size_t* n, size_t max, 
        int adaptive = true) {
        
        int rank, num_ranks;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &num_ranks);
        MPI_Datatype MPI_SIZE_T = mpiSize_t();
        int master=0;

        // Make the domain bounds to distribute across ranks
        double* d_rank_boundaries = decomposeDomain(rank, num_ranks, adaptive);

        MPI_Barrier(MPI_COMM_WORLD);

        // Tag particles to move, if there are any
        size_t original_n = *n;
        int* dest_ranks = nullptr; 
        if (original_n > 0) dest_ranks = static_cast<int*>(GPU_MALLOC_MANAGED(original_n * sizeof(int)));

        auto cfg = make_launch_1d(original_n);
        GPU_LAUNCH_KERNEL(tag_particles_for_migration, cfg.grid, cfg.block, cfg.shmem, 0,
                        data, dest_ranks, original_n, d_rank_boundaries, num_ranks);
        GPU_DEVICE_SYNCHRONIZE();
        MPI_Barrier(MPI_COMM_WORLD);

        // Count particles to move, excluding self
        size_t* send_counts = static_cast<size_t*>(GPU_MALLOC_MANAGED(num_ranks * sizeof(size_t)));
        GPU_MEMSET(send_counts, 0, num_ranks * sizeof(size_t));
        GPU_LAUNCH_KERNEL(count_particles_per_rank, cfg.grid, cfg.block, cfg.shmem, 0,
                        dest_ranks, send_counts, original_n, rank);
        GPU_DEVICE_SYNCHRONIZE();
        MPI_Barrier(MPI_COMM_WORLD);

        GPU_MEM_PREFETCH_ASYNC(send_counts, sizeof(size_t) * (size_t)num_ranks, GPUDevice::CPU);

        if (Verbosity::debug) {
            // planned sends equals tag distribution excluding self
            // sanity-check histograms
            vector<size_t> host_hist(num_ranks, 0);
            for (size_t i = 0; i < original_n; i++) {
                int d = dest_ranks[i];
                if (d >= 0 && d < num_ranks) host_hist[(size_t)d]++;
            }
            for (int r = 0; r < num_ranks; r++) {
                size_t expected = (r == rank) ? 0 : host_hist[(size_t)r];
                if (send_counts[r] != expected) {
                    fprintf(stderr, "Rank %d: send_counts[%d]=%zu != expected %zu\n",
                            rank, r, (size_t)send_counts[r], (size_t)expected);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
        }

        // Allocate send buffers
        ElectronDataPtrs* send_buffers = nullptr;
        allocateSendBuffers(send_buffers, send_counts, num_ranks);
        GPU_DEVICE_SYNCHRONIZE();

        MPI_Barrier(MPI_COMM_WORLD);

        // Pack the leavers
        size_t* send_offsets = static_cast<size_t*>(GPU_MALLOC_MANAGED(num_ranks * sizeof(size_t)));
        GPU_MEMSET(send_offsets, 0, num_ranks * sizeof(size_t));
        int* d_overflow = static_cast<int*>(GPU_MALLOC(sizeof(int)));
        GPU_MEMSET(d_overflow, 0, sizeof(int));

        GPU_LAUNCH_KERNEL(pack_movers, cfg.grid, cfg.block, cfg.shmem, 0,
                        data, send_buffers, dest_ranks, send_offsets, send_counts,
                        original_n, rank, num_ranks, d_overflow);
        GPU_DEVICE_SYNCHRONIZE();

        MPI_Barrier(MPI_COMM_WORLD);

        if (Verbosity::debug) {
            // Check allocations for sufficient space
            int h_overflow = 0; GPU_MEMCPY_D2H_ASYNC(&h_overflow, d_overflow, sizeof(int));
            if (h_overflow != 0) {
                fprintf(stderr, "Rank %d: pack_movers overflow (under-allocated send_buffers)\n", rank);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
            for (int r = 0; r < num_ranks; r++) {
                if (send_offsets[r] != send_counts[r]) {
                    fprintf(stderr, "Rank %d: send_offsets[%d]=%zu != send_counts[%d]=%zu\n",
                            rank, r, (size_t)send_offsets[r], r, (size_t)send_counts[r]);
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
        }

        GPU_MEM_PREFETCH_ASYNC(send_counts, num_ranks * sizeof(size_t), GPUDevice::CPU);
        GPU_DEVICE_SYNCHRONIZE();

        // Compute recv_counts and capacity
        vector<size_t> recv_counts;
        computeRecvCountsHost(send_counts, recv_counts);

        MPI_Barrier(MPI_COMM_WORLD);

        if (Verbosity::debug) {
            // Sanity checking
            // Same no. particles send and received
            // For ALL RANKS
            size_t global_sent = 0, global_recv = 0;
            for (int r = 0; r < num_ranks; r++) { global_sent += send_counts[r]; global_recv += recv_counts[r]; }
            MPI_Allreduce(MPI_IN_PLACE, &global_sent, 1, MPI_SIZE_T, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, &global_recv, 1, MPI_SIZE_T, MPI_SUM, MPI_COMM_WORLD);
            if (global_sent != global_recv) {
                fprintf(stderr, "Rank %d: global sends (%zu) != receives (%zu)\n", rank, global_sent, global_recv);
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }


        // Start index in the array
        size_t append_base = original_n;
        size_t recv_total  = computeRecvTotalExcludingSelf(recv_counts, rank);
        size_t send_total = 0; 

        for (int r = 0; r < num_ranks; r++) {send_total += send_counts[r];}
        if (original_n + recv_total + send_total > max) {
            fprintf(stderr, "Rank %d: Has %zu particles, due to receive %zu, send %zu, and has max %zu. \n", 
            rank, original_n, recv_total, send_total, max);
        }

        MPI_Barrier(MPI_COMM_WORLD);

        // Capacity check
        if (append_base + recv_total > max) {
            fprintf(stderr, "Rank %d: capacity exceeded: base=%zu recv=%zu max=%zu\n",
                    rank, append_base, recv_total, max);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }

        // Now get the starts
        vector<size_t> starts;
        computeStarts(recv_counts, num_ranks, rank, append_base, starts);

        MPI_Barrier(MPI_COMM_WORLD);

        if (Verbosity::debug) {
            // Check the start index < max
            verifyStartsWithinMax(starts, recv_counts, rank, max, num_ranks);
        }

        // Important!! 
        // otherwise MPI can get angry at managed mem
        GPU_MEM_PREFETCH_ASYNC(send_buffers, num_ranks * sizeof(ElectronDataPtrs), GPUDevice::CPU);
        GPU_DEVICE_SYNCHRONIZE();

        // Does transfer, waits, sets new n
        transfer(data, n, send_buffers, send_counts, recv_counts, starts,
            append_base, recv_total, rank, num_ranks, max);
        GPU_DEVICE_SYNCHRONIZE();

        MPI_Barrier(MPI_COMM_WORLD);

        // Mark movers dead in-place 
        GPU_LAUNCH_KERNEL(mark_movers_dead, cfg.grid, cfg.block, cfg.shmem, 0,
                        dest_ranks, data, rank, original_n);
        GPU_DEVICE_SYNCHRONIZE();

        MPI_Barrier(MPI_COMM_WORLD);

        // Clean up
        freeMem(send_buffers, num_ranks, send_counts, dest_ranks, send_offsets);
        MPI_Barrier(MPI_COMM_WORLD);

    }


}