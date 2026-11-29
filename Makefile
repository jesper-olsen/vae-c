CC = clang
CFLAGS = -Wall -Wextra -O3 -std=c23 -ffast-math -fno-finite-math-only -march=native -DNDEBUG
#CFLAGS = -Wall -O0 -std=c23 -g -fsanitize=address -fsanitize=undefined
LDFLAGS = -lm

# directory containing mnist.h (single-header loader, github.com/jesper-olsen/mnist-c)
MNIST_DIR ?= ../mnist-c

SRC := train.c gradcheck.c opt.c vae.c rng.c
HEADERS := opt.h vae.h rng.h

ASTYLE_OPTS := --style=kr \
               --indent=spaces=8 \
               --pad-oper \
               --pad-comma \
               --unpad-brackets \
               --squeeze-ws

.PHONY: all test clean fmt

all: train gradcheck

train: train.c opt.c vae.c rng.c $(HEADERS) $(MNIST_DIR)/mnist.h
	$(CC) $(CFLAGS) -I$(MNIST_DIR) -o $@ train.c opt.c vae.c rng.c $(LDFLAGS)

# double precision: finite differences are useless in float
gradcheck: gradcheck.c vae.c rng.c vae.h rng.h
	$(CC) $(CFLAGS) -DVAE_REAL=double -o $@ gradcheck.c vae.c rng.c $(LDFLAGS)

test: gradcheck
	./gradcheck

clean:
	rm -f train gradcheck

fmt:
	astyle $(ASTYLE_OPTS) $(SRC) $(HEADERS)
