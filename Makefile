CC     ?= gcc
CFLAGS ?= -O2 -Wall
LIBS   := -lfftw3 -lm

all: bin/diffusion1d bin/phasefield bin/coupled_ac_ch

bin/%: src/%.c
	@mkdir -p bin
	$(CC) $(CFLAGS) $< -o $@ $(LIBS)

clean:
	rm -rf bin

.PHONY: all clean

validate: all
	cd scripts && python3 validate_diffusion.py && python3 validate_phasefield.py && python3 validate_coupled.py

.PHONY: validate
