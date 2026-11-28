# Serving reruns

Data from rerunning the top 30 serving submissions on the public leaderboard.

We also ran these submissions on AgentX and include that data here.

| File | Contents |
|---|---|
| `reruns.csv` | Three reruns of each submission; place is by the median |
| `agentx.csv` | Each submission on AgentX: throughput relative to stock SGLang on AgentX traces, at up to 128 concurrent requests |
| `agentx-points.csv` | The AgentX runs at 1, 8, 16, 32 and 48 users: tokens/s per GPU, p90 inter-token latency, p90 time to first token, and throughput relative to stock |

Each AgentX score compares a build with stock SGLang on the same machine. Machine C had no stock run, so its builds are compared with the average of machines A and B. (Using either one alone gives the same ranking.)

## How AgentX was run

We ran a sweep based on SGLang's AgentX sweep from its [Muse Spark Open launch post](https://lmsys.org/blog/2026-10-15-meta-muse-spark-open) (SemiAnalysis's AgentX harness and traces, at 1, 8, 16, 32 and 48 sessions), on 8×H200 with SGLang's H200 recipe for the model. Every run differed from the post's setup as follows: 30 minutes of trace replay per point instead of an hour, real speculative decoding (the post forced an acceptance length of 4.16), and at most 128 running requests instead of 192. Each submission's own launch flags were applied on top of the sweep's.

Three submissions failed to start with the sweep's settings and were retried with one setting changed (`settings_changed` in `agentx.csv`): gogowhy and YounesElhjouji then finished; DongyunZou did not.

Each submission's code is its [pull request](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pulls).
