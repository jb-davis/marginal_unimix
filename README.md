# marginal-unmix

Modular PyTorch research repository testing whether **white-box marginal un-mixing** of positive and negative answer-conditioned self-teachers unlocks `0/16` (`K=0`) reasoning problems via standard offline blind SFT—without Teacher RL or LLM judges.

## Method Overview

At prefix $s$, the blind model distribution $p(v)$ is modeled as a mixture of trajectories that succeed ($q_+$, weight $w$) and fail ($q_-$, weight $1 - w$):

$$p(v) = w\,q_+(v) + (1 - w)\,q_-(v).$$

Using two answer-hinted forward passes of the same frozen checkpoint—$z_+$ conditioned on ground-truth integer $a^*$ and $z_-$ conditioned on empirical modal wrong answer $\hat{a}$—we define clamped log-odds:

$$d(v) = \mathrm{clamp}\!\left(\log\mathrm{softmax}(z_+) - \log\mathrm{softmax}(z_-),\, -40.0,\, 40.0\right).$$

Three synthetic trace generators are compared on the exact same mined `0/16` set, followed by identical blind SFT:

1. `naive_priv`: Standard vLLM sampling conditioned on the $a^*$ hint prompt.
2. `uncalibrated_bayes` (`calibrate_marginal=False`): 3-stream decoding with $c = \mathrm{logit}(w)$, sampling from $\mathrm{normalize}(p \cdot \sigma(d + c))$, updating $w \leftarrow \sigma(d[v_{\text{sampled}}] + c)$.
3. `marginal_unmix` (`calibrate_marginal=True`): 3-stream decoding solving $c \in [\mathrm{logit}(w)-40, \mathrm{logit}(w)+40]$ via 24 vectorized fp32 bisection iterations (zero `.item()` CPU-GPU syncs) such that $\sum_v p(v)\sigma(d(v) + c) = w$, sampling from $p(v)\sigma(d(v)+c)/w$, with $w \leftarrow \sigma(d[v_{\text{sampled}}] + c)$ and fast vLLM exact-token-ID suffix handoff once $w \ge 0.995$.

## Setup

### Option 1: Docker / Vast.ai (Recommended for rented GPUs)

Built on the official `vllm/vllm-openai` image (pre-baked CUDA, PyTorch, vLLM, and FlashAttention). The [Dockerfile](Dockerfile) pins the base image's `torch`/`vllm` versions so `pip` never breaks CUDA ABIs, clears the default `vllm serve` `ENTRYPOINT`, and sets `VLLM_WORKER_MULTIPROC_METHOD=spawn` for safe HF-to-vLLM handoff in Stage 02.

```bash
# Build & push your image for Vast.ai
docker build -t <dockerhub_user>/marginal-unmix:latest .
docker push <dockerhub_user>/marginal-unmix:latest

# Or run locally on a Linux GPU host
docker run --gpus all --ipc=host \
  -v $(pwd)/artifacts:/workspace/marginal_unmix/artifacts \
  -v $(pwd)/results:/workspace/marginal_unmix/results \
  -v ~/.cache/huggingface:/workspace/.cache/huggingface \
  -e HF_TOKEN=$HF_TOKEN \
  -it <dockerhub_user>/marginal-unmix:latest \
  bash scripts/run_pipeline.sh --smoke-test
```

**No-build Vast.ai option:** Rent a GPU using stock `vllm/vllm-openai:latest` (SSH/Jupyter launch mode, allocate >= 60 GB disk on `/workspace`), clone or upload this repo into `/workspace/marginal_unmix`, and run:

```bash
bash scripts/setup_vast.sh
bash scripts/run_pipeline.sh --smoke-test
```

### Option 2: Local `uv` environment

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
# On Linux CUDA nodes (e.g. 2x A100):
uv pip install -e ".[cuda,dev]"
```

## Unit Tests

```bash
pytest -v
```

## End-to-End Smoke Test

```bash
python scripts/00_prepare_data.py --smoke-test
python scripts/01_mine_blind.py --smoke-test --model Qwen/Qwen3-1.7B
python scripts/02_generate_traces.py --smoke-test --model Qwen/Qwen3-1.7B --arm all
python scripts/03_train_sft.py --smoke-test --model Qwen/Qwen3-1.7B --arm marginal_unmix --lr 1e-5
python scripts/04_merge_and_eval.py --smoke-test --base-model Qwen/Qwen3-1.7B
```

## Full Experiment Pipeline (2x A100)

```bash
# Stage 00: Filter clean integer answers, decontaminate (exact + char 4-gram TF-IDF >= 0.50), sample 3k
python scripts/00_prepare_data.py

# Stage 01: Mine 0/16 (K=0) prompts + empirical modal wrong answers a_hat
python scripts/01_mine_blind.py --model Qwen/Qwen3-1.7B --train-cap 800

# Stage 02: Generate G=8 traces per arm with exact TokensPrompt vLLM handoff
python scripts/02_generate_traces.py --model Qwen/Qwen3-1.7B --arm all

# Stage 03: Blind full-parameter bf16 SFT (distributed across 2x A100)
for arm in naive_priv uncalibrated_bayes marginal_unmix; do
  for lr in 1e-5 3e-5; do
    torchrun --nproc_per_node=2 scripts/03_train_sft.py \
      --model Qwen/Qwen3-1.7B --arm "$arm" --lr "$lr"
  done
done

# Stage 04: Materialize fp32->bf16 merged checkpoints theta(lambda) and evaluate in vLLM
python scripts/04_merge_and_eval.py --base-model Qwen/Qwen3-1.7B --lambdas 0.5 1.0
```
