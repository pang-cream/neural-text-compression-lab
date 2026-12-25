CXX ?= g++
NVCC ?= nvcc
CUDA_ARCH ?= sm_89
BUILD = work/build
NATIVE = $(addprefix $(BUILD)/,context_index.so bridge_rans.so bridge_text.so)

.PHONY: all
all: $(NATIVE)

.PHONY: cuda
cuda: all $(BUILD)/stream_rans.so

$(BUILD)/stream_rans.so: stream_rans.cu
	mkdir -p $(BUILD)
	$(NVCC) -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/%.so: %.cpp
	mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -Wall -Wextra -O3 -std=c++17 -fPIC -fopenmp -shared $< -o $@.tmp
	mv $@.tmp $@

NNCP = $(BUILD)/external/nncp-2024-06-05
NNCP_OBJ = $(addprefix $(NNCP)/,nncp.o cmdopt.o cp_utils.o arith.o preprocess.o cutils.o libnc.so)
NNCP_FLAGS = -Wall -Wextra -O3 -ffp-contract=off -std=c++17 -I$(NNCP)
NNCP_WRAP = -Wl,--wrap=write_sym,--wrap=read_sym,--wrap=nc_get_param_count,-rpath,'$$ORIGIN/'

.PHONY: trace
trace: $(NNCP)/nncp_trace

$(NNCP)/nncp_trace: dense/trace.cpp $(NNCP_OBJ) Makefile
	$(CXX) $(NNCP_FLAGS) $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

.PHONY: context mix
context: $(BUILD)/context $(BUILD)/causal.so $(BUILD)/variants.so
mix: trace context $(BUILD)/replay $(NNCP)/nncp_mix

$(BUILD)/context: dense/context.cpp dense/mix.hpp dense/range.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/causal.so: dense/causal.cpp dense/mix.hpp dense/range.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/variants.so: dense/variants.cpp dense/mix.hpp dense/range.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay: dense/replay.cpp dense/mix.hpp $(NNCP)/arith.o Makefile
	$(CXX) $(NNCP_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_mix: dense/trace.cpp dense/mix.hpp $(NNCP_OBJ) Makefile
	$(CXX) $(NNCP_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

.PHONY: extended
extended: $(BUILD)/context_plus $(BUILD)/replay_plus $(NNCP)/nncp_plus $(BUILD)/causal_plus.so

$(BUILD)/context_plus: dense/context.cpp dense/mix.hpp dense/windows.hpp dense/network.hpp dense/range.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -DBRG_PLUS $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/causal_plus.so: dense/causal.cpp dense/mix.hpp dense/windows.hpp dense/network.hpp dense/range.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -DBRG_PLUS -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_plus: dense/replay.cpp dense/mix.hpp dense/windows.hpp dense/network.hpp $(NNCP)/arith.o Makefile
	$(CXX) $(NNCP_FLAGS) -DBRG_PLUS $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_plus: dense/trace.cpp dense/mix.hpp dense/windows.hpp dense/network.hpp $(NNCP_OBJ) Makefile
	$(CXX) $(NNCP_FLAGS) -DWITH_MIX -DBRG_PLUS $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

# The CPU predictors use a fixed eight-way sum in this variant. Disable
# contraction to keep the bitstream independent of the compiler's FMA choice.
HISTORY_DEPS = dense/mix.hpp dense/windows.hpp dense/network.hpp dense/history.hpp dense/range.hpp
HISTORY_FLAGS = $(NNCP_FLAGS) -DBRG_PLUS -DBRG_ENHANCED -mavx2
$(BUILD)/context $(BUILD)/context_plus $(BUILD)/context_history: dense/costs.hpp
$(BUILD)/replay $(BUILD)/replay_plus $(BUILD)/replay_history: dense/costs.hpp
.PHONY: history
history: $(BUILD)/context_history $(BUILD)/replay_history $(NNCP)/nncp_history

$(BUILD)/context_history: dense/context.cpp $(HISTORY_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(HISTORY_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_history: dense/replay.cpp $(HISTORY_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(HISTORY_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_history: dense/trace.cpp $(HISTORY_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(HISTORY_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

RADIX_DEPS = $(HISTORY_DEPS) dense/singletons.hpp
RADIX_FLAGS = $(HISTORY_FLAGS) -DBRG_RADIX
.PHONY: radix
radix: $(BUILD)/context_radix $(BUILD)/replay_radix $(NNCP)/nncp_radix

$(BUILD)/context_radix: dense/context.cpp $(RADIX_DEPS) dense/costs.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(RADIX_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_radix: dense/replay.cpp $(RADIX_DEPS) dense/costs.hpp $(NNCP)/arith.o Makefile
	$(CXX) $(RADIX_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_radix: dense/trace.cpp $(RADIX_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(RADIX_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

.PHONY: compact
compact: $(BUILD)/catalog.so
$(BUILD)/catalog.so: dense/catalog.cpp dense/range.hpp dense/mix.hpp
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

.PHONY: forms
forms: $(BUILD)/forms.so
$(BUILD)/forms.so: dense/forms.cpp dense/range.hpp dense/network.hpp dense/mix.hpp dense/form_links.hpp
	mkdir -p $(BUILD)
	$(CXX) $(NNCP_FLAGS) -mavx2 -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

FUSION_DEPS = $(RADIX_DEPS) dense/lexical.hpp dense/gated.hpp dense/costs.hpp
FUSION_FLAGS = $(RADIX_FLAGS) -DBRG_FUSION
.PHONY: fusion
fusion: $(BUILD)/context_fusion $(BUILD)/replay_fusion $(NNCP)/nncp_fusion

$(BUILD)/context_fusion: dense/context.cpp $(FUSION_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(FUSION_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_fusion: dense/replay.cpp $(FUSION_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(FUSION_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_fusion: dense/trace.cpp $(FUSION_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(FUSION_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

CACHE_DEPS = $(FUSION_DEPS) dense/cache.hpp
CACHE_FLAGS = $(FUSION_FLAGS) -DBRG_CACHE
.PHONY: cache
cache: $(BUILD)/context_cache $(BUILD)/replay_cache $(NNCP)/nncp_cache

$(BUILD)/context_cache: dense/context.cpp $(CACHE_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(CACHE_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_cache: dense/replay.cpp $(CACHE_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(CACHE_FLAGS) $< $(NNCP)/arith.o -o $@.tmp -lz
	mv $@.tmp $@

$(NNCP)/nncp_cache: dense/trace.cpp $(CACHE_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(CACHE_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

BLEND_DEPS = $(CACHE_DEPS) dense/blend.hpp
BLEND_FLAGS = $(CACHE_FLAGS) -DBRG_BLEND
.PHONY: blend
blend: $(BUILD)/context_blend $(BUILD)/replay_blend $(NNCP)/nncp_blend

$(BUILD)/context_blend: dense/context.cpp $(BLEND_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(BLEND_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_blend: dense/replay.cpp $(BLEND_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(BLEND_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_blend: dense/trace.cpp $(BLEND_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(BLEND_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

CONT_DEPS = $(BLEND_DEPS) dense/continuation.hpp
CONT_FLAGS = $(BLEND_FLAGS) -DBRG_CONTINUATION
.PHONY: continuation
continuation: $(BUILD)/context_continuation $(BUILD)/replay_continuation $(NNCP)/nncp_continuation

$(BUILD)/context_continuation: dense/context.cpp $(CONT_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(CONT_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_continuation: dense/replay.cpp $(CONT_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(CONT_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_continuation: dense/trace.cpp $(CONT_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(CONT_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

FIELDS_DEPS = $(CONT_DEPS) dense/fields.hpp
FIELDS_FLAGS = $(CONT_FLAGS) -DBRG_FIELDS
.PHONY: fields
fields: $(BUILD)/context_fields $(BUILD)/replay_fields $(NNCP)/nncp_fields

$(BUILD)/context_fields: dense/context.cpp $(FIELDS_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(FIELDS_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_fields: dense/replay.cpp $(FIELDS_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(FIELDS_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_fields: dense/trace.cpp $(FIELDS_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(FIELDS_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

RETRIEVAL_DEPS = $(FIELDS_DEPS) dense/retrieval.hpp
RETRIEVAL_FLAGS = $(FIELDS_FLAGS) -DBRG_RETRIEVAL
.PHONY: retrieval
retrieval: $(BUILD)/context_retrieval $(BUILD)/replay_retrieval $(NNCP)/nncp_retrieval

$(BUILD)/context_retrieval: dense/context.cpp $(RETRIEVAL_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(RETRIEVAL_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_retrieval: dense/replay.cpp $(RETRIEVAL_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(RETRIEVAL_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_retrieval: dense/trace.cpp $(RETRIEVAL_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(RETRIEVAL_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

DUET_DEPS = $(FIELDS_DEPS) dense/duet.hpp
DUET_FLAGS = $(FIELDS_FLAGS) -DBRG_DUET
.PHONY: duet
duet: $(BUILD)/replay_duet $(NNCP)/nncp_duet

$(BUILD)/replay_duet: dense/replay.cpp $(DUET_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(DUET_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_duet: dense/trace.cpp $(DUET_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(DUET_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

SCORE_DEPS = $(FIELDS_DEPS) dense/reliability.hpp
SCORE_FLAGS = $(FIELDS_FLAGS) -DBRG_RELIABILITY
.PHONY: score stack stack-cpu
score: $(BUILD)/context_score $(BUILD)/context_lstm $(BUILD)/replay_score $(NNCP)/nncp_score
stack: stack-cpu $(BUILD)/replay_score $(NNCP)/nncp_pipe
stack-cpu: $(BUILD)/stack

$(BUILD)/context_score: dense/context.cpp $(SCORE_DEPS) Makefile
	mkdir -p $(BUILD)
	$(CXX) $(SCORE_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/context_lstm: dense/context.cpp $(SCORE_DEPS) dense/online_lstm.hpp Makefile
	mkdir -p $(BUILD)
	$(CXX) $(SCORE_FLAGS) -DBRG_ONLINE_LSTM $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/replay_score: dense/replay.cpp $(SCORE_DEPS) $(NNCP)/arith.o Makefile
	$(CXX) $(SCORE_FLAGS) $< $(NNCP)/arith.o -o $@.tmp
	mv $@.tmp $@

$(NNCP)/nncp_score: dense/trace.cpp $(SCORE_DEPS) $(NNCP_OBJ) Makefile
	$(CXX) $(SCORE_FLAGS) -DWITH_MIX $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

$(NNCP)/nncp_pipe: dense/trace.cpp $(NNCP_OBJ) Makefile
	$(CXX) $(NNCP_FLAGS) -DBRG_PIPE $(NNCP_WRAP) $(filter %.cpp %.o,$^) -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

# Keep older, hash-bound nncp_pipe deployments intact. Stage this executable in
# a new runtime as nncp_pipe alongside the corresponding unmodified LibNC files.
.PHONY: snapshot
snapshot: $(BUILD)/snapshot/nncp_pipe
$(BUILD)/snapshot/nncp_pipe: dense/trace.cpp dense/snapshot.c $(NNCP_OBJ) Makefile
	mkdir -p $(@D)
	$(CC) -Wall -O2 -I$(NNCP) -c dense/snapshot.c -o $(@D)/snapshot.o
	$(CXX) $(NNCP_FLAGS) -DBRG_PIPE $(NNCP_WRAP) -Wl,--wrap=nc_param_list_end $(filter %.cpp %.o,$^) $(@D)/snapshot.o -L$(NNCP) -lnc -o $@.tmp -lz -lm -lpthread
	mv $@.tmp $@

STACK_DEPS = dense/stack.cpp dense/stack_ans.hpp dense/trace_input.hpp $(SCORE_DEPS) dense/online_lstm.hpp dense/duet.hpp Makefile
STACK_FLAGS = $(SCORE_FLAGS) -DBRG_ONLINE_LSTM -DBRG_DUET -DBRG_STACK
$(BUILD)/stack: $(STACK_DEPS)
	mkdir -p $(BUILD)
	$(CXX) $(STACK_FLAGS) $< -o $@.tmp
	mv $@.tmp $@

.PHONY: ensemble stack-mlp ensemble-mlp route
route: $(BUILD)/route.so
$(BUILD)/route.so: dense/route.cpp
	mkdir -p $(BUILD)
	$(CXX) -O3 -Wall -Wextra -ffp-contract=off -std=c++17 -fPIC -shared $< -o $@.tmp
	mv $@.tmp $@

ensemble: $(BUILD)/ensemble
stack-mlp: $(BUILD)/stack_mlp
ensemble-mlp: $(BUILD)/ensemble_mlp
$(BUILD)/ensemble: $(STACK_DEPS) dense/ensemble.hpp
	mkdir -p $(BUILD)
	$(CXX) $(STACK_FLAGS) -DBRG_ENSEMBLE -fopenmp $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/stack_mlp: $(STACK_DEPS) dense/feed.hpp dense/category.hpp
	mkdir -p $(BUILD)
	$(CXX) $(STACK_FLAGS) -DBRG_FEED=128 -DBRG_FEED_RATE=88 $< -o $@.tmp
	mv $@.tmp $@

$(BUILD)/ensemble_mlp: $(STACK_DEPS) dense/feed.hpp dense/category.hpp dense/ensemble.hpp
	mkdir -p $(BUILD)
	$(CXX) $(STACK_FLAGS) -DBRG_ENSEMBLE -fopenmp -DBRG_FEED=256 -DBRG_FEED_RATE=70 $< -o $@.tmp
	mv $@.tmp $@

# Some older target recipes link $(filter %.cpp %.o,$^). Append the new
# header as a prerequisite without changing the first source in those rules.
$(BUILD)/replay $(addprefix $(BUILD)/replay_,plus history radix fusion cache blend continuation fields retrieval duet score): dense/trace_input.hpp
