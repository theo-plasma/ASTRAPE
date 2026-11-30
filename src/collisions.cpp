#include "../include/collisions.hpp"

namespace Collisions {

    GPU_DEVICE void elastic(Electron* incident, double molecular_weight, Random::rng_state_t &state) {
        double incident_energy = v2en(incident->vx, incident->vy, incident->vz) / constants::electron_volt; // in eV
        Scattering::Angles ScatteredAngles = Scattering::Isotropic(incident->vx, incident->vy, incident->vz, state);

        // most likely case first
        double mass_ratio = -1;
        if (!BENCHMARKING) {
            mass_ratio = constants::electron_mass / (molecular_weight * constants::amu);
        } else {
            mass_ratio = getMassRatio();
        }

        assert(mass_ratio > 0 && "Didn't initialize a mass ratio!\n");

        double energy_final = incident_energy * (1 - 2 * mass_ratio * (1 - cos(ScatteredAngles.chi)));
        double velocity_final = en2velocity(energy_final * constants::electron_volt);
        assert(energy_final > 0 && !isnan(energy_final)); // check for energy > 0 and energy not a NaN

        Scattering::SetVelocityAfterCollision(incident, ScatteredAngles, velocity_final);

    }

    GPU_DEVICE void excitation(Electron* incident, float threshold_energy, Random::rng_state_t &state) {
        double incident_energy = v2en(incident->vx, incident->vy, incident->vz) / constants::electron_volt; // in eV

        if (incident_energy > threshold_energy) { // threshold energy should be in eV
            double new_energy = incident_energy - threshold_energy;
            assert(new_energy > 0 && !isnan(new_energy)); // check for energy > 0 and energy not a NaN
            double new_velocity = en2velocity(new_energy * constants::electron_volt);

            Scattering::Angles ScatteredAngles = Scattering::Isotropic(incident->vx, incident->vy, incident->vz, state);
            Scattering::SetVelocityAfterCollision(incident, ScatteredAngles, new_velocity);
        }
    }

    GPU_DEVICE void ionization(Electron* incident, Electron* secondary, Electron* 
        photo, Ion* ion, Ion* photoion, float threshold_energy, rng_state_t& state, 
        CollisionCounters* counters, bool& ionized, double shape_param) {
        
        double incident_energy = v2en(incident->vx, incident->vy, incident->vz) / constants::electron_volt;

        if (incident_energy > threshold_energy) {

            double available_energy = incident_energy - threshold_energy;
            double energy_scattered, energy_ejected;

            // distribution of energy after ionisation...
            if constexpr (InitConditions::ionisation_scheme == InitConditions::IonisationScheme::Opal) {
                double R = rand_double(state);
                energy_ejected = shape_param * (R * atan((available_energy) / (2 * shape_param)));
                energy_scattered = available_energy - energy_ejected;
            } else {
                energy_scattered = available_energy * rand_float(state);
                energy_ejected = available_energy - energy_scattered;
            }

            Scattering::TwoParticleEmissionAngles AllAngles = Scattering::Ionization(energy_scattered, energy_ejected, threshold_energy,
                incident_energy, incident->vx, incident->vy, incident->vz, state);

            Scattering::Angles ScatteredAngles = Scattering::ConvertIonizedAngles(AllAngles, 0);
            Scattering::Angles EjectedAngles = Scattering::ConvertIonizedAngles(AllAngles, 1);

            double velocity_scattered = en2velocity(energy_scattered * constants::electron_volt);
            double velocity_ejected = en2velocity(energy_ejected * constants::electron_volt);

            assert(energy_scattered > 0 && !isnan(energy_scattered)); // check for realistic energy values
            assert(energy_ejected > 0 && !isnan(energy_ejected));

            secondary->x = incident->x;
            secondary->y = incident->y;
            secondary->z = incident->z;

            secondary->Ex = incident->Ex;
            secondary->Ey = incident->Ey;
            secondary->Ez = incident->Ez;

            secondary->weight = incident->weight;


            Scattering::SetVelocityAfterCollision(incident, ScatteredAngles, velocity_scattered);
            Scattering::SetVelocityAfterCollision(secondary, EjectedAngles, velocity_ejected);

            ion->x = incident->x;
            ion->y = incident->y;
            ion->z = incident->z;

            ion->mass = InitConditions::default_mass;
            ion->charge = InitConditions::default_charge;
            ion->alive = true;
            ion->weight = incident->weight;


            GPU_ATOMIC_ADD_SIZE_T(&(counters->generated), static_cast<size_t>(1));
            GPU_ATOMIC_ADD_SIZE_T(&(counters->ionised_w), static_cast<size_t>(incident->weight));

            ionized = true;

        }

    }

    GPU_DEVICE void attachment(Electron* incident, Ion* ion,
        float threshold_energy, CollisionCounters* counters, bool& attached) {
        
        double incident_energy = v2en(incident->vx, incident->vy, incident->vz) / constants::electron_volt; // in eV
        
        if (incident_energy > threshold_energy) {

            ion->x = incident->x;
            ion->y = incident->y;
            ion->z = incident->z;

            ion->mass = InitConditions::default_mass;
            ion->charge = -1;
            ion->alive = true;
            ion->weight = incident->weight;

            // Count with the weight BEFORE it is zeroed below
            GPU_ATOMIC_ADD_SIZE_T(&(counters->attached_w), static_cast<size_t>(incident->weight));

            incident->alive = false;
            incident->remaining_time = 0.0;
            incident->weight = 0;

            GPU_ATOMIC_ADD_SIZE_T(&(counters->attached), 1);

            attached = true;


        }

    }

    GPU_DEVICE void photoionization(Electron* incident, Electron* photo, Ion* photoion, 
        CollisionCounters* counters, bool& photoionized) {

        float psi = photoionProb(incident);

        // check for occurrence
        if (rand_float(incident->state) < psi) {

            // calc mean free path
            double mfp = meanFreePath(incident->state);
            
            // calc distance
            double d = -(1./mfp) * log(rand_float(incident->state));

            // calc angles
            float theta = 2 * M_PI * rand_float(incident->state);
            float phi = acos(2 * rand_float(incident->state) - 1);

            // calc final position
            double x = incident->x + (d * sin(theta) * cos(phi));
            double y = incident->y + (d * sin(theta) * sin(phi));
            double z = incident->z + (d * cos(theta));

            bool out_of_bounds = false;

            if (x >= (InitConditions::l_x) || x < (double)0.0) out_of_bounds = true;
            if (y >= (InitConditions::l_y) || y < (double)0.0) out_of_bounds = true;
            if (z >= (InitConditions::l_z) || z < (double)0.0) out_of_bounds = true;

            if (out_of_bounds) {

                x = incident->x;
                y = incident->y;
                z = incident->z;

            }

            // Set properties of photoelectron
            photo->x = x;
            photo->y = y;
            photo->z = z;

            photo->vx = 0;
            photo->vy = 0;
            photo->vz = 0;

            photo->Ex = incident->Ex;
            photo->Ey = incident->Ey;
            photo->Ez = incident->Ez;
            photo->weight = incident->weight;
            // State will be initialised later (in addElectron)


            // Set properties of photoion
            photoion->x = x;
            photoion->y = y;
            photoion->z = z;

            photoion->mass = InitConditions::default_mass;
            photoion->charge = InitConditions::default_charge;
            photoion->alive = true;
            photoion->weight = incident->weight;

            GPU_ATOMIC_ADD_SIZE_T(&(counters->generated), static_cast<size_t>(1));
            GPU_ATOMIC_ADD_SIZE_T(&(counters->photoionised_w), static_cast<size_t>(incident->weight));

            photoionized = true;


        }



    }

} // namespace Collisions
