# Build the from-scratch Qwen2 inference binary.
#
#   make build     - compile run_raw_qwen2
#   make run       - run inference (uses ../run-raw-model/R1-Distill-1.5B.gguf
#                    by default; override with GGUF=/path/to/model.gguf)
#   make clean     - remove the binary

CC      ?= cc
CSTD    ?= -std=c11
CFLAGS  ?= $(CSTD) -O3 -ffast-math -Wall -Wextra -Wno-unused-parameter
LDFLAGS ?=
LIBS    := -lm

# OpenMP gives a roughly N_CORES speedup on the matmul + attention.  Apple
# clang doesn't enable -fopenmp by default but understands -Xpreprocessor
# -fopenmp once libomp is on the prefix path.  Set OPENMP=0 to disable.
OPENMP  ?= 1
ifeq ($(OPENMP),1)
  UNAME_S := $(shell uname -s)
  ifeq ($(UNAME_S),Darwin)
    # `brew --prefix libomp` happily prints a path even when libomp isn't
    # actually installed, so test for the header before believing it.
    BREW_PREFIX := $(shell brew --prefix libomp 2>/dev/null)
    OMP_OK := $(if $(wildcard $(BREW_PREFIX)/include/omp.h),1,)
    ifneq ($(OMP_OK),)
      CFLAGS  += -Xpreprocessor -fopenmp -I$(BREW_PREFIX)/include
      LDFLAGS += -L$(BREW_PREFIX)/lib
      LIBS    += -lomp
    else
      $(warning libomp not found; building single-threaded. \
        `brew install libomp` to enable OpenMP.)
    endif
  else
    CFLAGS  += -fopenmp
    LIBS    += -lgomp
  endif
endif

TARGET := run_raw_qwen2
SRCS   := main.c gguf.c tokenizer.c qwen2.c
OBJS   := $(SRCS:.c=.o)
DEPS   := gguf.h tokenizer.h qwen2.h

GGUF      ?= ../run-raw-model/R1-Distill-1.5B.gguf
PROMPT    ?= Hello, my name is
N_PREDICT ?= 128
TEMP      ?= 0.8
CTX       ?= 2048

.DEFAULT_GOAL := help
.PHONY: help build run clean

help:
	@echo "Targets:"
	@echo "  make build     - build $(TARGET)"
	@echo "  make run       - ./$(TARGET) -m $(GGUF) -p \"\$$PROMPT\""
	@echo "  make clean     - remove build artifacts"
	@echo ""
	@echo "Variables: GGUF PROMPT N_PREDICT TEMP CTX OPENMP CC"

build: $(TARGET)

$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $^ $(LIBS)

%.o: %.c $(DEPS)
	$(CC) $(CFLAGS) -c -o $@ $<

run: build
	./$(TARGET) -m $(GGUF) -p "$(PROMPT)" -n $(N_PREDICT) -c $(CTX) --temp $(TEMP)

clean:
	rm -f $(TARGET) $(OBJS)
