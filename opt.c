#include "opt.h"
#include <stdlib.h>
#include <tgmath.h>

bool rmsprop_init(RmsProp *o, size_t n, real lr)
{
        o->n = n;
        o->lr = lr;
        o->alpha = (real)0.99;
        o->eps = (real)1e-8;
        o->square_avg = calloc(n, sizeof(real));
        o->grad_avg = calloc(n, sizeof(real));
        if (!o->square_avg || !o->grad_avg) {
                rmsprop_free(o);
                return false;
        }
        return true;
}

void rmsprop_free(RmsProp *o)
{
        free(o->square_avg);
        free(o->grad_avg);
        o->square_avg = o->grad_avg = NULL;
}

void rmsprop_step(RmsProp *o, real *params, const real *grads)
{
        const real a = o->alpha;
        for (size_t i = 0; i < o->n; i++) {
                real g = grads[i];
                o->square_avg[i] = a * o->square_avg[i] + (1 - a) * g * g;
                o->grad_avg[i] += (1 - a) * (g - o->grad_avg[i]);   // lerp, as torch
                // E[g^2] - E[g]^2 >= 0 mathematically; clamp rounding noise so sqrt can't give NaN
                real var = o->square_avg[i] - o->grad_avg[i] * o->grad_avg[i];
                params[i] -= o->lr * g / (sqrt(var > 0 ? var : 0) + o->eps);
        }
}
