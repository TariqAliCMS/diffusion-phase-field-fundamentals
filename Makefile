CC     ?= gcc
CFLAGS ?= -O2 -Wall
LIBS   := -lfftw3 -lm

all: bin/diffusion1d bin/phasefield

bin/%: src/%.c
	@mkdir -p bin
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

clean:
	rm -rf bin

.PHONY: all clean

# Rebuild every figure in docs/figures and every file in results/ (~3 min)
validate: all
	cd scripts && python3 validate_diffusion.py && python3 validate_phasefield.py

.PHONY: validate
