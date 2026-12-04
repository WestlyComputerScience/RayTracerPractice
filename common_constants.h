#ifndef COMMON_CONSTANTS_H
#define COMMON_CONSTANTS_H

/**
* A utility header used to aggregate common imports and methods.
*/

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#ifdef _OPENMP
#include <omp.h>
#endif

using std::make_shared;
using std::shared_ptr;

#ifdef USE_FLOAT
    using real = float;
#else
    using real = double;
#endif

const real infinity = std::numeric_limits<real>::infinity();

const real pi = 3.1415926535897932385;

inline unsigned int& random_seed_value() {
    static unsigned int seed = std::random_device{}();
    return seed;
}

inline void seed_random_generators(unsigned int seed) {
    random_seed_value() = seed;
}

inline std::mt19937& random_generator() {
#ifdef _OPENMP
    const unsigned int thread_index = static_cast<unsigned int>(omp_get_thread_num());
#else
    const unsigned int thread_index = 0;
#endif
    const unsigned int thread_seed = random_seed_value() + thread_index * 0x9e3779b9u;

    thread_local std::mt19937 generator;
    thread_local unsigned int generator_seed = 0;
    thread_local bool has_seed = false;

    if (!has_seed || generator_seed != thread_seed) {
        generator.seed(thread_seed);
        generator_seed = thread_seed;
        has_seed = true;
    }

    return generator;
}

inline real degrees_to_radians(real degrees) {
    return degrees * pi / 180.0;
}

inline real random_real() {
    thread_local std::uniform_real_distribution<real> distribution(0.0, 1.0);
    return distribution(random_generator());
}

inline real random_real(real min, real max) {
    return min + (max - min) * random_real();
}

inline int random_int(int min, int max) {
    return int(random_real(min, max + 1));
}

#include "interval.h"
#include "vec3.h"
#include "color.h"
#include "ray.h"

#endif