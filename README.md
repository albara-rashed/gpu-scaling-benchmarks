# GPU scaling and inference benchmarks

How accurately can rates measured on 8–128 GPUs predict throughput at 256? Five conventional baselines are evaluated on six published scaling curves. This is a retrospective analysis of measurements, not a new hardware run.

![Forecast errors by workload](errors.png)

## Reproduce locally

Python 3.12 in a fresh virtual environment, no GPU required:

    python -m pip install -r requirements.txt
    python -m unittest -v
    python study.py
    python benchmark.py zeco.csv --rates per-gpu > zeco-results.csv

## Forecast results

| Model | Mean absolute percentage error | Worst case |
|---|---:|---:|
| Quadratic | 2.57% | 10.41% |
| Amdahl | 4.33% | 8.26% |
| Universal Scalability Law | 4.33% | 8.26% |
| Linear | 16.61% | 46.05% |
| Ideal doubling | 16.98% | 47.32% |

Quadratic regression has the lowest mean error, but Amdahl has a smaller worst error. Each curve is fitted separately. Total throughput equals device count times per-device rate. Fit on 8, 16, 32, 64 and 128 GPUs only; score the single held-out 256-GPU point per curve. This evaluates extrapolation within known workloads, not transfer to unseen workloads.

Normalize count x and total throughput y by their 8-GPU values. Linear and quadratic regressions use ordinary least squares on y versus x. For USL, fit x/y − 1 against x − 1 and x(x − 1) by nonnegative least squares. Amdahl drops the second term. The extra term gives no improvement here. Ideal doubling doubles the last observed total.

See [individual forecasts](holdout.csv) and [sensitivity](summary.csv). Omitting each case from the mean in turn gives 1.01–2.98% for quadratic regression. These are sensitivity bounds, not confidence intervals. The six curves share a source and no replicate-level samples are available.

![Scaling across sequence lengths](scaling.png)

## Distributed scaling: 128 versus 256 GPUs

[ZeCO, page 24, Tables 5 and 6](https://openreview.net/pdf?id=eHRFb3DSZS#page=24) report tokens/s per GPU for a 1B model at 16k and 32k sequence lengths. This transcription covers the three methods with complete 8–256 GPU series; LASP1 lacks the largest measurements.

| Method | Sequence | Throughput retained | Extra runtime | GPU time saved |
|---|---:|---:|---:|---:|
| LASP2 | 16k | 73.7% | 35.8% | 32.1% |
| ZeCO | 16k | 55.2% | 81.3% | 9.4% |
| GLA | 16k | 52.3% | 91.0% | 4.5% |
| LASP2 | 32k | 65.6% | 52.4% | 23.8% |
| ZeCO | 32k | 52.8% | 89.3% | 5.3% |
| GLA | 32k | 51.4% | 94.7% | 2.6% |

At 16k, halving GPU count nearly doubles runtime for GLA but adds about a third for LASP2. These are within-method comparisons, not a ranking of absolute performance.

## Inference: throughput versus responsiveness

[Lambda Qwen3.5-397B-A17B](https://lambda.ai/inference-models/Qwen/Qwen3.5-397B-A17B), two summary tables in page order, 8 B200 GPUs, 8192 input and 1024 output tokens, concurrency 32. A and B are row identifiers, not independent repeats. Generation throughput differs by only 1 token/s (1269 vs 1268), yet reported time to first token differs by 3081 ms. Inter-token latency is 23 vs 20 ms. See [inputs](inference.csv) and [GPU seconds per 1000 generated tokens](inference-results.csv), computed as 1000 times GPU count divided by total generation rate. These two rows cannot establish scaling across GPU counts or explain the latency gap.

## Use your own measurements

CSV header: case followed by increasing positive GPU counts. Each row holds one comparable workload and positive token rates. Select total for aggregate rates or per-gpu for rates that need multiplying by GPU count. Do not mix units.

For throughput ratio r and GPU count ratio g, extra runtime is 1/r − 1 and GPU time saved is 1 − g/r. Negative savings are retained. These ratios assume fixed work and steady throughput. They do not measure latency distributions, output quality, power, billing or production savings.
