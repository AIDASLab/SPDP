# Copyright 2025 The SpInfer Authors. All rights reserved.
# Copyright 2023 The FLash-LLM Authors. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# host compiler
HOST_COMPILER ?= g++
CUDA_PATH ?= /usr/local/cuda
NVCC          := $(CUDA_PATH)/bin/nvcc -ccbin $(HOST_COMPILER)

# internal flags
NVCCFLAGS   := -m$(shell getconf LONG_BIT)
CCFLAGS     :=
LDFLAGS     :=

ALL_CCFLAGS :=
ALL_CCFLAGS += $(NVCCFLAGS)
ALL_CCFLAGS += $(addprefix -Xcompiler ,$(CCFLAGS))

ALL_LDFLAGS :=
ALL_LDFLAGS += $(ALL_CCFLAGS)
ALL_LDFLAGS += $(addprefix -Xlinker ,$(LDFLAGS))

# Debug build control
ifeq ($(DEBUG),1)
    ALL_CCFLAGS += -G -g -O0 -DDEBUG
    CCFLAGS += -g
    $(info [INFO] Debug build enabled: -G -g -O0 -DDEBUG)
else
    ALL_CCFLAGS += -O3
endif

# Common includes and paths for CUDA
INCLUDES  := -I/usr/local/cuda/include/ 
LIBRARIES := -lcublas -lcusparse

# Local SPDP library/header path
SPDP_INCLUDES := -I.. -I../build -I../csrc
SPDP_LIBS := -L../build -lSpMM_API

#
ifneq ($(SPUTNIK_PATH),)
	INCLUDES  += -I${SPUTNIK_PATH}
	LIBRARIES += -L${SPUTNIK_PATH}/build/sputnik/ -lsputnik -lglog 
endif
#

ifneq ($(USE_CUSPARSELT),)
    CUSPARSELT_ROOT ?= ${SPDP_KERNEL_HOME}/third_party/cusparselt
    CUSPARSELT_INC  := $(CUSPARSELT_ROOT)/include
    CUSPARSELT_LIB  := $(CUSPARSELT_ROOT)/lib

    # Prefer the headers from tar-installed cusparseLt (within SPDP)
    INCLUDES  := -I$(CUSPARSELT_INC) $(INCLUDES)

    # Prefer the library from tar-installed cusparseLt (within SPDP)
    # Put -L before -lcusparseLt so the link step resolves it from $(CUSPARSELT_LIB)
    LIBRARIES := -L$(CUSPARSELT_LIB) $(LIBRARIES) -lcusparseLt

    # Prevent runtime from accidentally picking up system-installed libcusparseLt.so
    # Embed RUNPATH/RPATH into the produced ELF (works reliably with your -Xlinker scheme)
    ALL_LDFLAGS += -Xlinker -rpath -Xlinker $(CUSPARSELT_LIB)
endif

ifneq ($(SPMM_PATH),)
    INCLUDES  += -I${SPMM_PATH}/build
    LIBRARIES += -L${SPMM_PATH}/build -lSpMM_API
endif


ifeq ($(PROFILE),1)
    CPPFLAGS += -DWARM_UP_ITERATION=0 -DBENCHMARK_ITERATION=1
    $(info [INFO] PROFILE mode enabled)
endif

ifeq ($(FIXED_SEED),1)
    CPPFLAGS += -DFIXED_SEED=1
    $(info [INFO] Fixed-seed enabled)
endif
################################################################################

# Gencode arguments
SMS ?= 80 86 89
# Generate SASS code for each SM architecture listed in $(SMS)
$(foreach sm,$(SMS),$(eval GENCODE_FLAGS += -gencode arch=compute_$(sm),code=sm_$(sm)))

ALL_CCFLAGS += --threads 0 --std=c++17
ALL_CCFLAGS += -maxrregcount=255 
ALL_CCFLAGS += --use_fast_math
ALL_CCFLAGS += --ptxas-options=-v,-warn-lmem-usage,--warn-on-spills
# For debugging in compute-sanitizer
ALL_CCFLAGS += -lineinfo
################################################################################
# Target rules
ALL_TARGETS := spmm_test_cusparse cusparse_mtx_bench spdp_mtx_bench spmm_test_spdp_v5 spmm_test_spdp_v5_only spmm_flash_llm_only spmm_test_spmm_v3_only
ifneq ($(SPUTNIK_PATH),)
ALL_TARGETS += spmm_test_sputnik spmm_test_sparta sputnik_mtx_bench
endif

all: $(ALL_TARGETS)

spmm_test_sparta.o:  spmm_test_sparta.cu spmm_test_utils.h sparTA.h
	$(EXEC) $(NVCC) $(INCLUDES) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_sparta: spmm_test_sparta.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)
    
spmm_test_sputnik.o:  spmm_test_sputnik.cu spmm_test_utils.h sparTA.h
	$(EXEC) $(NVCC) $(INCLUDES) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_sputnik: spmm_test_sputnik.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)
    
spmm_test_cusparse.o:  spmm_test_cusparse.cu spmm_test_utils.h sparTA.h
	$(EXEC) $(NVCC) $(INCLUDES) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_cusparse: spmm_test_cusparse.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)

cusparse_mtx_bench.o: mtx/cusparse_mtx_bench.cu mtx/mtx_loader.h
	$(EXEC) $(NVCC) $(INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

cusparse_mtx_bench: cusparse_mtx_bench.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)

sputnik_mtx_bench.o: mtx/sputnik_mtx_bench.cu mtx/mtx_loader.h sputnik_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

sputnik_mtx_bench: sputnik_mtx_bench.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES)

spdp_mtx_bench.o: mtx/spdp_mtx_bench.cu spmm_test_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(SPDP_INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spdp_mtx_bench: spdp_mtx_bench.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES) $(SPDP_LIBS)

spmm_test_spdp_v5.o: spmm_test_spdp_v5.cu spmm_test_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(SPDP_INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_spdp_v5: spmm_test_spdp_v5.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES) $(SPDP_LIBS)

spmm_test_spdp_v5_only.o: spmm_test_spdp_v5_only.cu spmm_test_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(SPDP_INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_spdp_v5_only: spmm_test_spdp_v5_only.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES) $(SPDP_LIBS)

spmm_flash_llm_only.o: spmm_flash_llm_only.cu spmm_test_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(SPDP_INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_flash_llm_only: spmm_flash_llm_only.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES) $(SPDP_LIBS)

spmm_test_spmm_v3_only.o: spmm_test_spmm_v3_only.cu spmm_test_utils.h
	$(EXEC) $(NVCC) $(INCLUDES) $(SPDP_INCLUDES) $(CPPFLAGS) $(ALL_CCFLAGS) $(GENCODE_FLAGS) -o $@ -c $<

spmm_test_spmm_v3_only: spmm_test_spmm_v3_only.o
	$(EXEC) $(NVCC) $(ALL_LDFLAGS) $(GENCODE_FLAGS) -o $@ $+ $(LIBRARIES) $(SPDP_LIBS)

clean:
rm -f spmm_test.o spmm_test_sparta.o spmm_test_sparta spmm_test_sputnik.o spmm_test_sputnik spmm_test_cusparse.o spmm_test_cusparse cusparse_mtx_bench.o cusparse_mtx_bench sputnik_mtx_bench.o sputnik_mtx_bench spdp_mtx_bench.o spdp_mtx_bench spmm_test_spdp_v2_only.o spmm_test_spdp_v3_only.o spmm_test_spdp_v3_int4_only.o spmm_test_spdp_v3_nodp_flat_only.o spmm_test_spdp_v4.o spmm_test_spdp_v4_only.o spmm_test_spdp_v4_int4_only.o spmm_test_spdp_v5.o spmm_test_spdp_v5 spmm_test_spdp_v5_only.o spmm_test_spdp_v5_only spmm_flash_llm_only.o spmm_flash_llm_only spmm_test_spmm_v3_only.o spmm_test_spmm_v3_only spmm_test_spmm_v3.o spmm_test_spmm_v3
