#pragma once
#include <cmath>
#include <iostream>
#include <math.h>
#include <stdlib.h>
#include <cassert>
#include "backend.hpp"
#include "random.hpp"
#include "electron.hpp"
#include "collisions.hpp"
#include "move.hpp"
#include "cs_container.hpp"
#include "null_collision.hpp"
#include "counters.hpp"
#include "collision_info.hpp"
#include "init_conditions.hpp"

/*
This file declares Collider.
Collider chooses the correct collision based on the calculated collision index.
*/

GPU_DEVICE inline int collide(Electron* incident, Electron* secondary, Electron* photo, 
    Ion* ion, Ion* photoion, CollisionInfo* info, CSContainer* cs, 
    rng_state_t &local_generator, CollisionCounters* counters, bool& attached) {

    /*      ARGUMENT LIST
        - incident: the colliding electron
        - secondary: in case of ionisation, the secondary particle
        - photo: in case of photoionisation, the photoelectron
        - ion: in case of ionisation, the ion created
        - photoion: in case of photoionisation, the photoion created
        - info: struct containing nu_max, dt and similar
        - cs: pointer to object containing ALL electron cross-sections for all gases, in a CSContainer structure.   
        - local_generator: local variable of the electron's random state
        - counters: count how many of each collision for data output
        - attached: tracks whether attachment occurred.
    */


    // ------------------------- Get the correct collision type
    double nu_max = info->nu_max;   // avoid many lookups to managed memory
    int collision_process = NullCollision::getCollisionProcess(incident->vx, incident->vy, incident->vz, 
        nu_max, local_generator, cs);
    int collision_index = NullCollision::getCollisionIndex(collision_process, cs);

    // These can be gotten later, but doing so gives compiler warnings
    double threshold_energy = NullCollision::getThresholdEnergy(collision_process, cs);
    double molecular_weight = NullCollision::getMolWeight(collision_process, cs);
    double shape_param = NullCollision::getShapeParam(collision_process, cs);
    // -------------------------
    
    bool ionized = false;
    bool photoionized = false;

    switch(collision_index) {
        case 0:
            break;
        case 1:
            Collisions::elastic(incident, molecular_weight, local_generator);
            break;
        case 2:
            Collisions::excitation(incident, threshold_energy, local_generator);
            break;
        case 3:
            Collisions::ionization(incident, secondary, photo, ion, photoion, 
                threshold_energy, local_generator, counters, ionized, shape_param);
            if constexpr (InitConditions::photoionisation_enabled) {
                Collisions::photoionization(incident, photo, photoion, counters, photoionized);
            }
            break;
        case 4:
            Collisions::attachment(incident, ion, threshold_energy, counters, attached);
            break;
        case 9999:
            break;
        default:
            printf("Got collision index: %d \n", collision_index);
            assert (!"The default case of switch: COLLIDER was reached.");
    }

    if (ionized && photoionized) return 2;
    if (ionized) return 1;
    if (photoionized) {
        // for the edge case when photoionisation occurs but ionisation doesnt 
        // (only happens when ion is out of domain)
        // moves the photoion into the secondary slot so the right physics are written in update
        *secondary = *photo;
        *ion = *photoion;
        return 1;

    }
    
    return 0;



}

