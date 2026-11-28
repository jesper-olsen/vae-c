CC = clang
CFLAGS = -Wall -Wextra -O3 -std=c23 -ffast-math -fno-finite-math-only -march=native -DNDEBUG
#CFLAGS = -Wall -O0 -std=c23 -g -fsanitize=address -fsanitize=undefined
LDFLAGS = -lm

SRC := gradcheck.c vae.c rng.c
HEADERS := vae.h rng.h

ASTYLE_OPTS := --style=kr \
               --indent=spaces=8 \
               --pad-oper \
               --pad-comma \
               --unpad-brackets \
               --squeeze-ws

.PHONY: all test clean fmt

all: gradcheck

# double precision: finite differences are useless in float
gradcheck: $(SRC) $(HEADERS)
	$(CC) $(CFLAGS) -DVAE_REAL=double -o $@ $(SRC) $(LDFLAGS)

test: gradcheck
	./gradcheck

clean:
	rm -f gradcheck

fmt:
	astyle $(ASTYLE_OPTS) $(SRC) $(HEADERS)
