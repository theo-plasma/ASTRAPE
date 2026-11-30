#pragma once
#include "backend.hpp"
#include <omp.h>
#include <mpi.h>
#include "electron.hpp"
#include "move.hpp"
#include "collide.hpp"
#include "collision_info.hpp"
#include "cs_container.hpp"
#include "random.hpp"
#include "counters.hpp"
#include "device_helpers.hpp"
#include "rebalance.hpp"
#include "poisson/field.hpp"
#include <AMReX_MultiFab.H>
#include <AMReX_Array4.H>
#include <AMReX_REAL.H>
#include <AMReX_Geometry.H>

using namespace gpu;

namespace PushAndCollide {

    namespace Debugging {

        GPU_DEVICE bool miniCollider(Electron* electron, Electron* secondary, Ion* ion, 
            rng_state_t& state);

        GPU_DEVICE void updateParticle(Electron* electron, Electron* secondary, Ion* ion, 
            CollisionInfo* info, CSContainer* cs, CollisionCounters* counters, 
            ElectronSystem* electrons, int id);
    
    }

    GPU_KERNEL void mobilityStep(ElectronSystem electrons, IonSystem ions,
                                CollisionInfo* info, CSContainer* cs,
                                CollisionCounters* counters,
                                Fields f, size_t n_launch);

    GPU_KERNEL void reset(ElectronSystem electrons, double poisson_time);

    GPU_HOST bool shouldRebalance(size_t n, size_t max);

    GPU_HOST void iterativeKernels(ElectronSystem electrons, IonSystem ions, 
        CollisionInfo* info, CSContainer* cs, CollisionCounters* counters, 
        double poisson_time, Fabs& mfs);

}

GPU_HOST void processElectrons(ElectronSystem electrons, IonSystem ions, 
    CollisionInfo* info, CSContainer* cs, CollisionCounters* counters, 
    double poisson_time, Fabs& mfs);
