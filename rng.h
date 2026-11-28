#ifndef RNG_H
#define RNG_H

#include <stdint.h>

// xoshiro256** (Blackman & Vigna), state seeded via splitmix64.
typedef struct {
        uint64_t s[4];
        double spare;   // cached second Box-Muller deviate
        int has_spare;
} Rng;

void rng_seed(Rng *r, uint64_t seed);
uint64_t rng_next(Rng *r);
double rng_uniform(Rng *r);   // uniform in [0, 1)
double rng_normal(Rng *r);    // standard normal

#endif
