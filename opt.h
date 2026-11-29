#ifndef OPT_H
#define OPT_H

#include <stddef.h>
#include "vae.h"

// torch.optim.RMSprop(lr=lr, centered=True) with the other defaults: alpha 0.99,
// eps 1e-8, momentum 0, weight_decay 0. Both averages start at zero (no bias correction).
typedef struct {
        size_t n;
        real lr, alpha, eps;
        real *square_avg;   // EMA of g^2
        real *grad_avg;     // EMA of g
} RmsProp;

[[nodiscard]] bool rmsprop_init(RmsProp *o, size_t n, real lr);
void rmsprop_free(RmsProp *o);
void rmsprop_step(RmsProp *o, real *params, const real *grads);

#endif
