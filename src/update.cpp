#include "../include/update.hpp"

using namespace Random;

namespace PushAndCollide {
    
    // We put the debuggers here to avoid polluting the global namespace
    namespace Debugging {
        // DEBUGGER FUNC
        // just creates some new particles
        // Doesn't use cross-sections or anything like that
        GPU_DEVICE bool miniCollider(Electron* electron, Electron* secondary, Ion* ion, 
            rng_state_t& state) {

            bool ionised = false;

            float R = rand_float(state);

            if (R < 0.01) ionised = true;

            if (ionised) {

                secondary->alive = false;    // until after threadfence later

                secondary->x = electron->x;
                secondary->y = electron->y;
                secondary->z = electron->z;

                secondary->vx = rand_float(state) * electron->vx;
                secondary->vy = rand_float(state) * electron->vy;
                secondary->vz = rand_float(state) * electron->vz;

                secondary->Ex = electron->Ex;
                secondary->Ey = electron->Ey;
                secondary->Ez = electron->Ez;

                //secondary->remaining_time = electron->remaining_time;
                secondary->weight = electron->weight;

            }

            return ionised;


        }



        // DEBUGGER FUNCTION
        // Represents one mobility step
        GPU_DEVICE void updateParticle(Electron* electron, Electron* secondary, Ion* ion, 
            CollisionInfo* info, CSContainer* cs, CollisionCounters* counters,
            ElectronSystem* electrons, int id) {

            //printf("Processing particle %d! \n", id);
            move(electron, info->dt);

            // to begin with, to see how it processes if at all

            bool ionised = miniCollider(electron, secondary, ion, electron->state);

            if (ionised) {

                size_t new_idx = static_cast<size_t>(atomicAdd(
                            reinterpret_cast<unsigned long long*>(electrons->n),  1ULL));

                
                electrons->addElectron(*secondary, new_idx);

                __threadfence();

                electrons->data.alive[new_idx] = true;

                printf("Particle %d made new particle at idx %zu with time %g and live status %d!",
                    id, new_idx, electrons->data.remaining_time[new_idx], electrons->data.alive[new_idx]);
            }

            electron->remaining_time -= info->dt;
            printf("Processed particle %d, rem time is %g! \n", id, electron->remaining_time);

        }

    }

    // Resets all particles to have poisson time as remaining time IF they are not dead
    GPU_KERNEL void reset(ElectronSystem electrons, double poisson_time) {
    
    int id = blockIdx.x * blockDim.x + threadIdx.x;

        __syncthreads();

        if (id < *electrons.n) {

            if (electrons.data.alive[id]) electrons.data.remaining_time[id] = poisson_time;

        }

    }

    // Represents one mobility step
    // Called by the iterativeKernels
    GPU_KERNEL void mobilityStep(ElectronSystem electrons, IonSystem ions, CollisionInfo* info, CSContainer* cs,
                                CollisionCounters* counters, Fields f, size_t n_launch){


        // Get unique thread index
        int id = blockIdx.x * blockDim.x + threadIdx.x;
        // Local variables 

        // The colliding electron
        Electron e;
        // Created by ionisation (secondary)
        Electron s;
        // Created by photoionisation (secondary)
        Electron pi;
        // Created by ionisation
        Ion ion;
        // Created by photoionisation (secondary)
        Ion photoion;

        __syncthreads();

        // This timestep procsses particles that existed WHEN IT WAS LAUNCHED
        // the created particles get updated on the next one
        // otherwise we grab particles still being written!!
        if (id < n_launch) {

            // Get particle to work on
            e = electrons.get(id);

            // Check whether particle is valid
            if (e.alive) {
                
                move(&e, info->dt);

                // Swarm experiments: unbounded domain and background field
                // only (E is set at initialisation and copied to secondaries)
                if constexpr (!InitConditions::swarm) {

                    // Has it flown out of the domain
                    electrons.checkBounds(e);

                    // Get new values of field (since particle has moved)
                    Field::gather(f, &e);
                }

                bool attached = false;
                    
                // Collider returns num new particles
                int created = 0; 
                if (e.alive) created = collide(&e, &s, &pi, &ion, &photoion, info, cs, e.state, counters, attached);

                // If a particle has been added
                if (created >= 1) {

                    //Id of new particle
                    size_t new_id = static_cast<size_t>(atomicAdd(
                        reinterpret_cast<unsigned long long*>(electrons.n),  1ULL));

                    if (new_id < *electrons.max) {
                        // Add its data to the array
                        electrons.addElectron(s, new_id);

                        // Do not remove
                        __threadfence();

                        // Give the particle its status and time AFTER threadfence
                        electrons.data.alive[new_id] = true;
                        electrons.data.remaining_time[new_id] = e.remaining_time - info->dt;

                    } else {
                        printf("Error: I reached a place I shouldn't. Was trying to add electron number %zu. Capacity is: %zu\n", 
                        new_id, *electrons.max);
                    }
                    


                    // Add ion to array
                size_t ion_id = static_cast<size_t>(atomicAdd(
                        reinterpret_cast<unsigned long long*>(ions.n),  1ULL));

                    if (ion_id < *ions.max) {
                        ions.addIon(ion, ion_id);
                    } else {
                        printf("Error: I reached a place I shouldn't. Was trying to add ion number %zu. Capacity is: %zu \n", 
                        ion_id, *ions.max);
                    }
    
                    if (created > 1) {

                        // Get ID of photoelectron    
                        size_t photo_id = static_cast<size_t>(atomicAdd(
                        reinterpret_cast<unsigned long long*>(electrons.n),  1ULL));

                        if (photo_id < *electrons.max) {
                            // Add its data to the array
                            electrons.addElectron(pi, photo_id);

                            // Do not remove
                            __threadfence();

                            // Give the particle its status and time AFTER threadfence
                            electrons.data.alive[photo_id] = true;
                            electrons.data.remaining_time[photo_id] = e.remaining_time - info->dt;

                        } else {
                            printf("Error: I reached a place I shouldn't. Was trying to add photoelectron number %zu. Capacity is: %zu \n", 
                                photo_id, *electrons.max);
                        }

                        size_t photoion_id = static_cast<size_t>(atomicAdd(
                        reinterpret_cast<unsigned long long*>(ions.n),  1ULL));

                        if (photoion_id < *ions.max) {
                            ions.addIon(photoion, photoion_id);
                        } else {
                            printf("Error: I reached a place I shouldn't. Was trying to add photoion number %zu. Capacity is: %zu \n", 
                                photoion_id, *ions.max);
                        }

                    }

                    
                }

                if (attached) {

                    size_t ion_id = static_cast<size_t>(atomicAdd(
                        reinterpret_cast<unsigned long long*>(ions.n),  1ULL));

                    if (ion_id < *ions.max) {
                        ions.addIon(ion, ion_id);
                    } else {
                        printf("Error: I reached a place I shouldn't. Was trying to add negative ion number %zu. \n", 
                                ion_id);
                    }

                }

            

                e.remaining_time -= info->dt;

                // Return to the array
                electrons.save(e, id);

            }


            

        }
    }

    GPU_HOST bool shouldRebalance(size_t n, size_t max) {
        
        // Does this rank trigger
        int local_trigger = (n > 0.75 * max) ? 1 : 0;

        // Check if any rank triggered
        int global_trigger = 0;
        MPI_Allreduce(&local_trigger, &global_trigger, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

        if (global_trigger > 0) return true; 
        return false;
    }


    // Launches a kernel for each mobility timestep
    GPU_HOST void iterativeKernels(ElectronSystem electrons, IonSystem ions, 
        CollisionInfo* info, CSContainer* cs, CollisionCounters* counters, 
        double poisson_time, Fabs& mfs) {

        // Set remaining time back to t_p
        auto cfg = make_launch_1d(*electrons.n);
        GPU_LAUNCH_KERNEL(reset, cfg.grid, cfg.block, cfg.shmem, 0, electrons, poisson_time);

        // How many t_c within this t_p
        int iterations = floor(poisson_time / info->dt);

        // Make fields object for getting new field after each t_c
        Fields f = make_fields(mfs);

        for (int i = 0; i < iterations; i++){

            // Get kernel launch params (iteratively because *n changes)
            GPU_DEVICE_SYNCHRONIZE();

            // Get this ONCE, because *n changes
            size_t n_launch = *electrons.n;     
            cfg = make_launch_1d(n_launch);

            GPU_LAUNCH_KERNEL(mobilityStep, cfg.grid, cfg.block, cfg.shmem, 0, electrons, ions, info, cs, counters, f, n_launch);
            
            // Check every X iteration (for performance)
            if (i % 5 == 0) {

                if (shouldRebalance(*electrons.n, *electrons.max)) {

                    rebalance(*electrons.n, electrons.data, *electrons.max);

                }
            }
            


        }

        GPU_DEVICE_SYNCHRONIZE();

    }

}   // end namespace push and collide

GPU_HOST void processElectrons(ElectronSystem electrons, IonSystem ions, CollisionInfo* info, 
    CSContainer* cs, CollisionCounters* counters, double poisson_time, Fabs& mfs) {
    
    // Launches kernels for each t_c to process electrons
    PushAndCollide::iterativeKernels(electrons, ions, info, cs, counters, poisson_time, mfs);

    // For safety
    GPU_DEVICE_SYNCHRONIZE();

    
}
