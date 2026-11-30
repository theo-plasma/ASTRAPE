#pragma once 

#include <cassert>
#include "constants.hpp"
#include "init_conditions.hpp"
#include "electron.hpp"

// Helper functions for collisions


inline GPU_HOST GPU_DEVICE float photoionProb(Electron* incident) {

    float local_field = magnitude(incident->Ex, incident->Ey, incident->Ez);
    float reduced_field = local_field / InitConditions::ambient_pressure;

    float W = -1;

    if (reduced_field < 3000 * constants::mmHg) {
        W = 5.00e-2;
    } else if (reduced_field < 5000 * constants::mmHg) {
        W = 0.12;
    } else if (reduced_field < 10000 * constants::mmHg) {
        W = 8.0e-2;
    } else if (reduced_field < 20000 * constants::mmHg) {
        W = 6.0e-2;
    } else {
        printf("Unrecognised field! Reduced field is %f!\n", reduced_field);
        assert(W > 0 && "Did not choose a value of W!");
    }

    assert(W > 0 && "Did not choose a value of W!");

    float psi = W * InitConditions::quenching_factor;

    assert(psi > 0 && psi < 1 && "Got unphysical values of psi!");

    return psi;

}

inline GPU_DEVICE double meanFreePath(rng_state_t& state) {

    double K1 = constants::K1 * 0.2 * InitConditions::ambient_pressure;
    double K2 = constants::K2 * 0.2 * InitConditions::ambient_pressure;

    double gamma = constants::gamma1 + (rand_float(state) * (constants::gamma2 - constants::gamma1));
    double exponent = (gamma - constants::gamma1) / (constants::gamma2 - constants::gamma1);
    double mfp = K1 * pow((K2 / K1), exponent);

    return mfp;

}