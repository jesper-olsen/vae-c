CC = clang
CFLAGS = -Wall -Wextra -O3 -std=c23 -ffast-math -fno-finite-math-only -march=native -DNDEBUG
#CFLAGS = -Wall -O0 -std=c23 -g -fsanitize=address -fsanitize=undefined
LDFLAGS = -lm

# directory containing mnist.h (single-header loader, github.com/jesper-olsen/mnist-c)
MNIST_DIR ?= ../mnist-c

# Optional BLAS for the linear layers: Accelerate on macOS (default there), elsewhere
# `make OPENBLAS=1`. `make BLAS=0` uses the plain C loops.
UNAME := $(shell uname -s)
ifneq ($(BLAS),0)
  ifeq ($(UNAME),Darwin)
    BLAS_FLAGS := -DVAE_BLAS -framework Accelerate
  endif
  ifdef OPENBLAS
    BLAS_FLAGS := -DVAE_BLAS -lopenblas
  endif
endif

SRC := train.c demo.c gradcheck.c opt.c vae.c rng.c
HEADERS := opt.h vae.h rng.h

ASTYLE_OPTS := --style=kr \
               --indent=spaces=8 \
               --pad-oper \
               --pad-comma \
               --unpad-brackets \
               --squeeze-ws

.PHONY: all test clean fmt

all: train demo gradcheck

train: train.c opt.c vae.c rng.c $(HEADERS) $(MNIST_DIR)/mnist.h
	$(CC) $(CFLAGS) -I$(MNIST_DIR) -o $@ train.c opt.c vae.c rng.c $(BLAS_FLAGS) $(LDFLAGS)

# reads a model written by `./train ... --save FILE`; writes gnuplot matrices, see demo.gp
demo: demo.c vae.c rng.c vae.h rng.h $(MNIST_DIR)/mnist.h
	$(CC) $(CFLAGS) -I$(MNIST_DIR) -o $@ demo.c vae.c rng.c $(BLAS_FLAGS) $(LDFLAGS)

# double precision: finite differences are useless in float
gradcheck: gradcheck.c vae.c rng.c vae.h rng.h
	$(CC) $(CFLAGS) -DVAE_REAL=double -o $@ gradcheck.c vae.c rng.c $(BLAS_FLAGS) $(LDFLAGS)

test: gradcheck
	./gradcheck

clean:
	rm -f train demo gradcheck

fmt:
	astyle $(ASTYLE_OPTS) $(SRC) $(HEADERS)
