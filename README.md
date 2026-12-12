# rtv_accel

[![CI](https://github.com/AshwinSri23/rtv_accel/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/AshwinSri23/rtv_accel/actions/workflows/ci.yml)

A simulated AI chip, together with a compiler that allows a real language model to run on it.

The chip does not exist as silicon, and instead exists as a C++ program (a *simulator*) that behaves exactly as the chip
would, one instruction at a time. The compiler translates a real, downloaded language model into the chip's own machine
language. Together, they allow us to show that the chip design works by running real software on it. The largest model
we have run so far is **Gemma-4-26B-A4B**, a 26-billion-parameter mixture-of-experts model, which holds a conversation
across several turns.

## At a glance

- **A real 26B model runs correctly on the chip.** Gemma-4-26B-A4B on the simulated chip agrees with the Hugging Face
  reference: the top-5 next tokens are identical in 24 of 24 steps, and every logit is within 5.3e-5.
- **A measured bottleneck, found and fixed.** A roofline analysis showed that decoding spent about 72% of its time
  waiting for DRAM, because the compiler could keep only 4 steps of loads in flight. Since the chip's one DMA engine
  completes loads in order, one dependency tag per step is enough, so the compiler now keeps 10 steps in flight with no
  change to the instruction set. Decoding went from about **817M to 414M simulated cycles per token** (from 30% to
  60% of the DRAM bandwidth limit).
- **Cycle counts that are checked.** The systolic array's per-tile timing matches
  [SCALE-Sim](https://github.com/scalesim-project/SCALE-Sim) exactly on 43 shapes, and the timing rules are pinned by
  hand-calculated tests. Everything is simulated: nothing here has run on silicon.
- **The whole stack:** its own instruction set, a C++ cycle-level simulator, a TVM compiler backend and an early Linux
  driver. 56 tests run in CI, together with a gate that fails if any program's cycle count changes.

![rtv_accel roofline: before and after step-tagged prefetch](bench/data/roofline.png)

*Each point is a program on the simulated chip. Hollow markers are the same programs before the prefetch change.
The sloped line is the DRAM bandwidth limit and the flat line is the 16x16 array's compute limit. Details are in
[Speed](#speed).*

Gemma is the main target, but it was not the first model. The chip and the compiler were first built and checked on
**Qwen3-0.6B**, a small dense model, and most of the design decisions that Gemma relies on were made there, including
the 4-bit weight format and the comparisons against Hugging Face. Qwen3 is still supported, and its tests still check
the compiler at a real model's full dimensions.

For readers who are new to this area, "The ideas you need" covers the background that the rest of this document builds
on.

## Contents

1. [The ideas you need](#the-ideas-you-need)
2. [How the project fits together](#how-the-project-fits-together)
3. [How a model runs: dense and mixture-of-experts](#how-a-model-runs-dense-and-mixture-of-experts)
4. [Making the weights small: quantisation](#making-the-weights-small-quantisation)
5. [Try it](#try-it)
6. [What has been verified, and what has not](#what-has-been-verified-and-what-has-not)
7. [Speed](#speed)
8. [Where things are](#where-things-are)

## The ideas you need

**A language model is mostly large tables of numbers and one operation.** Models such as Gemma or Qwen are built as a
stack of *layers*, and each layer mostly multiplies the current token's vector of numbers by large matrices of learned
values, known as the *weights*. As a result, matrix multiplication (a *GEMM*) accounts for nearly all of the work, and a
chip designed to perform it quickly and cheaply is known as an *NPU* (neural processing unit).

**Text is generated one token at a time.** A *token* is a piece of a word, and in order to produce each new token the
model runs every layer once for that token, a step known as *decode*. Each token also looks back at all of the earlier
tokens through *attention*, which uses stored results called the *KV cache* (the "keys" and "values" kept for every
earlier token).

**Two kinds of model appear in this project.**
- A **dense** model uses all of its weights for every token. Qwen3-0.6B is the small dense model that the project
  started with. It has 28 layers and 0.6 billion weights, which is small enough to run every layer on the simulator in
  minutes, and as a result it is where each new part of the compiler was first checked against Hugging Face.
- A **mixture-of-experts (MoE)** model contains many separate smaller networks ("experts") in each layer, and a small
  *router* looks at each token and selects only a few experts for it. Gemma-4-26B-A4B has 128 experts per layer and uses
  8 per token, which means only about 4 billion of its 26 billion weights are used for any one token. Since the choice
  of experts depends on the data, MoE models are harder to compile than dense ones, because the program cannot be fixed
  ahead of time.

**Weights are stored in fewer bits to save memory.** The Gemma file used here keeps each weight in 4 bits rather than
32, which is known as *quantisation* (described below), and the chip multiplies directly with the 4-bit weights.

**A simulator differs from real hardware.** The simulator counts the cycles that each instruction would take, so it also
provides a rough estimate of performance. However, it runs on an ordinary computer and is therefore much slower than a
real chip would be.

## How the project fits together

```
  A downloaded model            THE COMPILER                  THE SIMULATED CHIP
  (weights on disk)             (Python, uses Apache TVM)     (C++ program: rtv_sim)

  Qwen3-0.6B  ──┐                                             ┌──────────────────────┐
  Gemma-4 GGUF ─┴─►  turns the model's math  ──►  a stream  ─►│ runs each instruction│─► the model's
                     into the chip's own          of 16-byte    │ exactly as silicon   │   output
                     instructions                 instructions  │ would                │
                                                                └──────────────────────┘
```

- **The chip (`inc/`, `src/`).** The chip is a C++ program with a 128-bit instruction format, a large but slow **DRAM**,
  a small but fast 64 KiB **SRAM** that is managed by software, and a 16×16 grid of multiply-add units that performs the
  matrix maths. It has no knowledge of language models and only follows instructions. This separation is important
  because it allows the compiler and the simulator to check each other independently.
- **The compiler (`toolchain/`).** The compiler takes a model and produces the instruction stream along with a memory
  image of the weights. It uses *Apache TVM* to schedule the maths onto the chip's operations, and then walks through
  the result and writes out the instructions. One rule guides the design, which is that **the hardware will keep
  changing, but the compiler should stay the same.** When part of a model does not fit the chip, we change the compiler
  rather than the instruction set.
- **The host.** A small number of tasks remain on the ordinary CPU, namely looking up a token's embedding, choosing the
  next token and, for MoE models, choosing the experts. These tasks involve decisions or table lookups that the chip's
  simple instructions are unable to express. The Python program that performs them also launches the simulator and
  communicates with it.

## How a model runs: dense and mixture-of-experts

**One program per layer is reused across layers.** Layers of the same shape have the same instructions apart from *where
their weights are stored in memory*. As a result, the compiler builds the program once and patches the memory addresses
for each further layer, a process known as *relocation*, which avoids recompiling the program 30 times.

**Attention depends on position.** Token number 40 reads a different set of cache entries from token number 41. Since
the cache is stored in tiles of 16 tokens, the compiler compiles two positions in each tile and *derives* the rest by
shifting addresses.

**Dense layer (Qwen3).** Each layer is a single program, with attention first and then the feed-forward network. The
host feeds in the token's vector, runs the layers in order and applies the final output projection (the "lm head") to
choose the next word. Relocation, the derived attention positions and the graph-driven compiler path were all built on
Qwen3's dense layers first, and the MoE programs below reuse the same pieces.

**MoE layer (Gemma-4).** Each layer is made up of *two* programs, with a decision between them:

1. **Program A** runs attention, the dense part of the feed-forward network and the router, which scores all 128
   experts.
2. **The host** converts the scores into probabilities and selects the 8 best experts.
3. **Program B** runs those 8 experts. Its instruction stream is always the same, and only the memory addresses of the
   chosen experts' weights are patched in.

As a result, the chip only ever receives programs of a fixed shape, while the choice that depends on the data is made
on the host in between. We also built an experimental variant in which the chip selects one expert itself using a
special "argmax and add an offset" instruction (top-1 routing, with no round trip to the host). This variant works,
including with the more complex quantisation formats, but Gemma uses the host path because it requires the top 8
experts.

## Making the weights small: quantisation

The Gemma file stores its weights in the **Q4_0** format, in which every 32 weights share one scale and each weight is a
4-bit whole number. The chip has a matching mode (known as **INT4W**), which means the weights load with no loss of
precision. Activations, the numbers that flow through the model, remain as 32-bit floats.

**The 4-bit format was chosen on Qwen3, before Gemma was added.** We measured how much each format raised Qwen3-0.6B's
perplexity on 2048 WikiText-2 tokens (FP32 scores 29.39, and lower is better), using `toolchain/quant_study.py`:

| Weights | Bits per weight | Perplexity | Change from FP32 |
|---|---|---|---|
| BF16 | 16 | 29.39 | 0 |
| INT8, one scale per output channel | 8 | 29.69 | +1.0% |
| INT4, one scale per 32 weights, simple rounding | 5 | 34.88 | +19% |
| INT4, one scale per 32 weights, GPTQ rounding | 5 | 30.77 | +4.7% |

Simple rounding to 4 bits was too lossy on a model this small, so the INT4 weights for Qwen3 are rounded with
*GPTQ* (`toolchain/quant_gptq.py`), which pushes each weight's rounding error onto the weights not yet rounded. The
chip's INT8W and INT4W modes were added for these results, and the 32-weight group size turned out to be the same one
that Gemma's Q4_0 file uses, so Gemma needed no new hardware. The INT4 weights for all 28 Qwen3 layers take 275 MB,
compared with 1,762 MB in FP32.

Other common formats (Q8_0, Q6_K and Q4_K) also work without any new hardware. The compiler splits each of these weights
into one or two 4-bit *planes* plus a small correction term, and the chip then adds them back together. This approach
has been tested on small models and is exact to about one part in ten million, although no real file in those formats
was available to test.

## Try it

To run the project, you will need a C++17 compiler and CMake, as well as Python with Apache TVM in a virtual environment
at `.venv-tvm` in the repository root. Running the large model additionally requires the Q4_0 GGUF file, about 16 GB of
free disk space for the memory image (`~/.cache/rtv_accel`) and roughly 24 GB of free RAM while it runs.

**One-time setup of the Python environment.** The compiler runs inside a virtual environment named `.venv-tvm` in the
repository root. Since the repository has no install script, the steps used to create the current environment
(Python 3.14) are recorded below:

```
python3 -m venv --system-site-packages .venv-tvm
.venv-tvm/bin/pip install apache-tvm==0.26.0 "apache-tvm-ffi<0.1.15" ml_dtypes numpy scipy tokenizers safetensors jinja2 transformers psutil
```

`apache-tvm-ffi` is deliberately pinned below 0.1.15, because version 0.1.15 and later cause TVM 0.26.0 to crash (a
segmentation fault in `Tensorize`). The environment needs `apache-tvm` (the compiler framework), `numpy`, `tokenizers`
and `jinja2` (for the chat prompt template), `safetensors` (for reading Hugging Face checkpoints) and `transformers`,
which is used only for its tokenizer, so PyTorch is neither needed nor installed. Comparisons against Hugging Face's
reference model do require PyTorch and therefore run in a separate environment. These steps were written from the
existing environment and have not been tested on a clean machine, so a version may need to be adjusted if it is no
longer available.

**See it work in one command.** `./demo.sh` builds the simulator if needed and checks a tiny Gemma-4 on the chip against
Hugging Face, which takes about a minute. When given the real GGUF (`./demo.sh path/to/gemma-4-26B_q4_0-it.gguf`, or
the default `~/models/gguf/` location), it then compares all 30 layers of Gemma-4-26B-A4B against Hugging Face one layer
at a time and has the chip answer a question. The full run takes about 5 minutes and should print 7/7 and 4/4 passed,
followed by "The capital of France is Paris."

**Build the simulator and run the tests**

```
cmake -B build && cmake --build build
cd build && ctest
```

The suite contains 56 tests and takes about three and a half minutes. It compares the chip's results with independent
calculations, including a small random Gemma-4 against Hugging Face's reference.

GitHub Actions runs the same suite on every push and pull request, with each test as its own parallel job, and it also
checks a few things that the suite alone does not. The C++ has to build without warnings under both GCC and Clang, and
the whole suite is run a second time with AddressSanitizer and UndefinedBehaviorSanitizer, which catch out-of-bounds
memory accesses and undefined behaviour inside the simulator. Python is checked with `ruff` and C++ with `clang-format`
(the rules are in `ruff.toml` and `.clang-format`). It is worth noting that CI also guards speed, not only correctness.
Since the simulator's timing model is deterministic, the same program always takes the same number of cycles on any
machine, and as a result `bench/perf_gate.py` can compare a few benchmark programs against the counts saved in
`bench/data/perf_baseline.json` and fail if any of them changes by even one cycle. When a change is meant to alter the
counts, `bench/perf_gate.py --update` rewrites the baseline, and the new numbers are committed together with the change
that caused them.

**Chat with Gemma-4-26B-A4B (multi-turn)**

```
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf \
    --chat --max-ctx 512 --max-new 40
```

The model takes a minute or two to load and then generates about one token every 3.4 seconds. The model and KV cache
remain loaded between turns, so each turn only processes the tokens that it has not already seen. An empty line ends
the chat.

**One-shot prompt, or just the first few layers (quick check)**

```
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf \
    --prompt "What is the capital of France?" --steps 8
.venv-tvm/bin/python toolchain/gemma4_model.py --gguf /path/to/gemma-4-26B_q4_0-it.gguf --layers 6 \
    --prompt-ids 2,3,4,5 --steps 2
```

**The small dense model:** `.venv-tvm/bin/python toolchain/generate.py --prompt "The capital of France is"` runs
Qwen3-0.6B. It requires the checkpoint to be downloaded and is very slow when running all 28 layers.

**Memory note.** The simulator holds the whole 16 GB image, and the compiler can also use additional worker processes to
compile ahead of time (`RTV_COMPILE_WORKERS`). By default, their number is chosen based on the free memory (1 for the
full model on a 31 GB machine, and up to 3 for small models), and setting `RTV_COMPILE_WORKERS=0` turns them off when
memory is limited.

**Try it in a container, with no setup.** `docker build -t rtv_accel . && docker run --rm rtv_accel` builds the simulator
and runs the small random Gemma-4, checking it against the saved Hugging Face reference with no download, followed by a
short cycle sweep. The tiny model produces random text, while the real 26B model requires the GGUF file as described
above.

**Benchmarks.** `bench/matmul_sweep.py` measures the effect of prefetch depth, memory bandwidth and latency, and batch
size on one real Gemma expert matrix multiplication, while `bench/precision_study.py` estimates what BF16, FP16 and FP8
activations would do to the real model. `bench/prefetch_study.py` sweeps prefetch depth against DRAM latency and batch size, `bench/roofline.py` places each program against the chip's compute and
bandwidth limits, and `bench/scalesim_check.py` compares the array timing with SCALE-Sim (it needs SCALE-Sim installed
separately, so it does not run in CI). All of these numbers are simulator cycles or an emulation, not measurements on
silicon.

**Another array size.** The size of the PE array is a single number in the chip configuration, and
`RTV_HAL=toolchain/hal_config_8x8.json` runs the same compiler for an 8x8 array (`toolchain/rtv_tvm/test_retarget_8x8.py`).
Sizes above 16x16 are refused, because the SRAM layout is unable to hold their tiles.

## What has been verified, and what has not

**Verified**
- The real Gemma-4-26B-A4B on the simulated chip agrees with the Hugging Face reference after every layer. Across three
  chat prompts of eight tokens each, the top-5 token ids match in 24 of 24 cases, with logits within 5.3e-5. Perplexity
  on the first 47 tokens of the WikiText-2 test set (`bench/data/wikitext2_test_48_ids.json`) is 7122.17 on the chip
  and 7122.17 for the reference, with each token's log-probability within 6.2e-5 (`toolchain/gemma4_validate.py`, rerun
  on 2026-12-12 with the step-tagged prefetch loop). This value is high because an instruction-tuned model is scoring
  raw text, the start of a Wikipedia article, so it shows that the two agree rather than that the model performs well on
  the text.
- A scripted three-turn chat on the full 30-layer model gave correct answers, including recalling a name from the first
  turn, and reused the saved KV cache between turns.
- Sliding-window attention on the real model matches the reference when the window is shrunk to 5 and 21 tokens.
- The full 28-layer Qwen3-0.6B on the chip generates exactly the same tokens as Hugging Face with BF16 weights, and with
  INT8 or INT4 weights it matches Hugging Face running the same quantised weights (`toolchain/hf_compare.py`). This
  comparison is also what found a missing attention scale (1/sqrt(head_dim)) that every test against our own numpy
  references had missed, because the same misunderstanding was in both.
- Perplexity measured on the chip matches PyTorch for Qwen3-0.6B in every weight format: 45.5234 against 45.5214 for
  INT4 on 63 WikiText-2 tokens, with each token's log-likelihood within 1.1e-4 (`toolchain/chip_ppl.py`).
- The systolic-array timing matches [SCALE-Sim](https://github.com/scalesim-project/SCALE-Sim), an independent
  simulator, exactly for each tile on 43 shapes covering 16x16 and 8x8 arrays, from 1 to 16 rows, and one real Gemma
  expert (`bench/scalesim_check.py`). The remaining difference is that this chip double-buffers its weights and starts
  each tile before the previous one drains, while SCALE-Sim runs tiles strictly one after another. Over 16 tiles this
  makes SCALE-Sim about 3x slower.
- All 56 automated tests pass, including exact comparisons of each speedup against the plain version. Two of them load
  the real Qwen3-0.6B checkpoint and run it at its full dimensions, one through a multi-step decode loop with a growing
  KV cache, and both skip themselves when the checkpoint is not downloaded, as is the case in CI.

**Not verified**
- The real 1024-token sliding window has not been run past 1024 tokens, since this takes hours on the simulator.
- Q4_K, Q8_0 and Q6_K have not been run on a real model file, since none was available, and have only been tested on
  small random models.
- Nothing has been run on real silicon, as this project is simulation only. The cycle model's DRAM is a fixed latency at a
  fixed bandwidth, so it does not model bank conflicts or row hits.

## Speed

On a laptop with 8 cores, generation takes about **3.4 seconds per token** for the full 30-layer model once it is running
(the mean over positions 1 to 19, measured on 2026-11-28), while the first token takes about 12 s. Of this time, about
2.6 s is spent in the simulator, which runs on a single core, and 0.8 s is spent in the Python driver patching the
compiled programs for each layer. The figure was 4.8 s per token before two changes were made. First, each layer type's
program is now analysed once and reused for all 30 layers, and second, the SwiGLU activation now moves one row rather
than a 16-row tile during decode, which reduced DRAM traffic from 6.15 to 3.94 GB per token. It is worth noting that
this is the speed of the *simulator* on a laptop rather than the speed of the chip.

**The chip's own speed** comes from the simulator's cycle model. For the real Gemma-4-26B-A4B at batch 1, decoding takes
about **414 million cycles per token**, which is about 0.41 s per token (2.4 tokens/s) at the configured 1 GHz. This
figure is extrapolated to all 30 layers from a 6-layer run (`bench/gemma_moe_metrics.py`). Prefetching makes it 11.2x
faster than running every instruction one after another.

The cycle model treats the 16x16 array as weight-stationary. A matrix multiplication with M rows occupies the array for
max(M, 16) cycles, and its results arrive 16 + M - 2 cycles later, while the next one is already starting. Weights are
double-buffered, as in TPU v1. Loads and stores share one DMA engine at 16 bytes per cycle with a 120-cycle DRAM latency,
and stores do not stall the core. Vector operations process 16 elements per cycle. `toolchain/rtv_tvm/test_timing_model.py`
checks these rules against cycle counts worked out by hand.

**Where the time went, and the fix** (`bench/roofline.py`, `bench/prefetch_study.py`; the chart is at the top of this
page). Each token moves 3.94 GB from DRAM, so DRAM bandwidth alone sets a floor of about 246 million cycles. Decoding
used to reach only about 30% of that limit, and about 72% of its cycles were spent waiting for loads to arrive.

The cause was the prefetch loop of the 4-bit weight matrix multiplication. Each of its 7,744 steps per expert loads an
activation row, a weight tile and (every other step) a row of scales, and each load took its own dependency tag, so at
most 4 steps could be in flight. A step's loads take about 134 cycles to land (120 cycles of latency and 14 of transfer)
while a step computes in about 16, so about 9 steps have to be in flight to hide the wait. Because the chip has one DMA
engine and it finishes loads in the order they were issued, waiting for a step's last load also covers every load
before it. The compiler now uses one tag per step, which allows up to 12 steps in flight with no change to the
instruction set, and the default depth is 10. The operand slots in SRAM were also packed to their real sizes (64 bytes
for one activation row and 128 bytes for a 4-bit weight tile, instead of 1 KB each), and 10 steps use about 2.9 KB of
the 64 KB.

| | Before (4 steps in flight) | After (10 steps) | |
|---|---|---|---|
| One Gemma expert matrix multiplication | 388,789 cycles | 127,820 cycles | 3.04x |
| Gemma-4-26B decode, cycles per token | ~817M | ~414M | 1.98x |
| Gemma-4-26B decode, share of the DRAM limit | ~30% | ~60% | |

The expert matrix multiplication now runs within 3% of the array's own limit, which is 16 cycles per step to shift each
weight tile in. Results are unchanged, since the same tests and the Hugging Face comparison pass with the new loop.

**What is left.** At a 240-cycle DRAM latency, 12 tags are no longer enough (about 17 would be needed), and this is the
point at which a hardware change, such as a wider tag field or larger transfers per tag, would pay off. In the experts
program, the expert matrix multiplications are now only about 45% of the cycles, and most of the rest is non-matrix work
(norms, activations, routing and combining) whose loads are not prefetched. At batch 16, a single expert matrix
multiplication is at the bandwidth limit, but most of its traffic reloads the same activation tile (it moves 9.2 MB,
of which 7.9 MB is activations reloaded once per output column and 1.2 MB is weights), so a different loop order would
do the same work with far less data. These are
the next things to fix.

## Where things are

| Path | What it is |
|---|---|
| `inc/`, `src/` | The simulated chip: instruction decoder, memory model, 16×16 math array, the `rtv_sim` program |
| `toolchain/tvm_backend.py`, `toolchain/rtv_tvm/` | The compiler, and its tests (`test_*.py`) |
| `toolchain/gemma4_model.py` | Runs Gemma-4: weight placement, relocation, MoE routing, multi-turn chat |
| `toolchain/gemma4_gguf.py`, `gguf_reader.py` | Read the GGUF file and its quantisation formats |
| `toolchain/quant_planes.py` | Splits Q4_K / Q8_0 / Q6_K weights into 4-bit planes plus a correction |
| `toolchain/gemma4_validate.py` | Compares the chip with Hugging Face for validation |
| `toolchain/generate.py` | Runs Qwen3-0.6B, and holds the simulator session that the Gemma driver also uses |
| `toolchain/checkpoint_loader.py`, `hf_loader.py` | Load a Hugging Face Qwen3 checkpoint into the chip's layout |
| `toolchain/hf_compare.py`, `chip_ppl.py` | Compare Qwen3 on the chip with Hugging Face: tokens, and perplexity |
| `toolchain/quant_study.py`, `quant_gptq.py` | The Qwen3 quantisation study, and the GPTQ export of its INT4 weights |
| `bench/` | Benchmarks, the cycle-count gate (`perf_gate.py`) and their saved results (`data/`) |
| `.github/workflows/ci.yml` | CI: lint, GCC and Clang builds, the test matrix, sanitizers and the cycle-count gate |
| `driver/` | An early Linux kernel driver for the chip |
