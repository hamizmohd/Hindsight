# Local performance and recovery measurements

Synthetic decisions on Windows 11 build 26300, Core i5-1235U, 12 logical CPUs,
7.68 GiB physical RAM. Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1, PyArrow 27.0.0,
FastAPI 0.170.3 and Uvicorn 0.58.0. One run per size on a shared laptop.
Time excludes data generation and imports. Throughput divides rows by combined
preparation and execution time. CPU seconds measure the evaluating process.
Peak working set includes its imports. Input sizes are rounded, and JSON size
uses Python's default serialization. Results are observations, not service targets.

| Rows | Users | Parquet MiB | Prepare s | Judge s | CPU s | Peak MiB | Rows/s | JSON bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 2,000 | 1 | 0.183 | 1.999 | 1.578 | 119 | 4,583 | 15,519 |
| 100,000 | 20,000 | 12 | 0.274 | 2.079 | 1.812 | 246 | 42,499 | 15,612 |
| 1,000,000 | 200,000 | 112 | 1.394 | 8.066 | 9.016 | 525 | 105,708 | 15,748 |
| 3,000,000 | 600,000 | 335 | 5.965 | 29.808 | 34.938 | 739 | 83,861 | 15,784 |
| 10,000,000 | 2,000,000 | 1,116 | 7.553 | 48.908 | 53.500 | 1,317 | 177,113 | 15,941 |

The harness streams 200,000-row generation chunks with five decisions per user,
four features, six actions, two metrics and three device values. All five runs
approved the stronger simulated candidate. This checks the verdict direction
only. See [calibration](statistical-validation.md) for separate accuracy tests.
From one to three million rows, throughput fell about 21% and preparation took
4.3 times as long. A single run cannot distinguish memory pressure, filesystem
cost and competing work. No speedup is claimed. Repeat on an idle host before
changing the implementation.

```sh
python benchmarks/scale.py size --rows 10000
python benchmarks/scale.py size --rows 100000
python benchmarks/scale.py size --rows 1000000
python benchmarks/scale.py size --rows 3000000
python benchmarks/scale.py size --rows 10000000
python benchmarks/scale.py crowd --clients 4 --seconds 5
python benchmarks/scale.py crash --rounds 2
```

Four loopback clients saw 37 reads/s (median 58 ms, p95 224 ms) and 11 writes/s
(median 79 ms, p95 179 ms). No requests failed. All 56 increments counted and
59 events verified. Two forced server exits produced two retries, 29 acknowledged
increments, no count discrepancies, no hanging runs and 36 verified events.
This short SQLite exercise says little about network partitions or sustained load.

**Capacity limit of this test.** The first session stopped at three million
with 846 MiB free. A later run at `221f392` used the same size harness after
the other test workers exited. Available physical memory was 1,426 MiB before
generation. An external monitor would stop the evaluator below 1,400 MiB
of available commit or after ten consecutive samples below 230 MiB free RAM
at 0.2-second intervals. Neither condition triggered. The extra monitor is
not part of the command above. This run used the default policy without
replication. Its higher throughput cannot establish a speedup across sessions.
Use an isolated host with several GiB of spare RAM and temporary storage.
Temporary disk high water,
long-run leaks and a matched large-log baseline remain unmeasured.
The [pilot results](pilot/synthetic-pilot-results.md)
exercise different shapes and concurrency without isolating their performance costs.

## Repeated service evaluations

Run `python benchmarks/endurance.py` on Windows or Linux. The script reuses
`scale.py` to generate a single set of 10,000 synthetic decisions. It calls
`prepare` and `execute` serially in one process with a growing temporary SQLite
database. It disables signing for this process and uses the same startup
settings as the CLI and server. Both default OpenBLAS and OpenMP to one
thread before importing NumPy. Explicit environment settings take priority.
For direct library use, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`
before importing numerical libraries if you need the same configuration.
Every 50 runs the benchmark stops if peak resident memory or sampled
Windows private committed memory exceeds 350 MiB. Allow extra headroom
between checks.

With library thread defaults, an exploratory run exceeded the budget. A
repeat measured 612.70 MiB private commit after 50 timed runs despite peak
resident memory of only 143.29 MiB. Monitoring resident size alone missed
this pressure. These shared-host measurements cannot isolate the cost of
an individual thread or predict other BLAS implementations.

The [recorded Windows run](../benchmarks/results/endurance.json) used one
thread for each library. After five warmups, 400 evaluations took 93.465
seconds wall time and 86.141 CPU seconds, including report comparisons and
sampling. Throughput was 42,797 rows/s while other tests ran. Per-window
median latency ranged from 203 to 242 ms and p95 from 226 to 326 ms.
All 405 reports matched exactly and approved. The final check found 405
saved evaluations and verified 810 events outside the timed loop.

Peak resident memory including startup and verification was 119.03 MiB.
Private committed memory rose from 128.36 MiB after warmup to 133.06 MiB at
the end. The last three samples stayed within 0.40 MiB of each other. The
temporary folder grew from 2,448,797 bytes at run 50 to 8,949,149 bytes at
run 400 including the same 1,232,285 input bytes throughout. Samples miss
short-lived files. A single minute of repeated identical inputs cannot rule
out slow leaks, measure HTTP overhead or predict mixed production workloads.

## Matched in-memory comparisons

Run `python benchmarks/scale.py shapes --rows 20000`. Each row uses the same
20,000 simulated decisions and a true gain of 0.04232. The wider input adds
12 noise features. Splitting each action into four equally likely variants
preserves the candidate-to-logger probability ratio. The last case merges
3,000 of 4,000 users into one customer with 75% of traffic.

| Features | Actions | Users | Seconds | Cumulative peak MiB | Gain | Decision |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 6 | 4,000 | 1.4017 | 103 | 0.04450 | Approve |
| 16 | 6 | 4,000 | 0.0557 | 111 | 0.04460 | Approve |
| 4 | 24 | 4,000 | 0.0605 | 118 | 0.04455 | Approve |
| 16 | 24 | 4,000 | 0.0792 | 122 | 0.04476 | Approve |
| 4 | 6 | 1,001 | 0.0623 | 122 | 0.04457 | Insufficient evidence |

All five intervals covered the simulated gain. The concentration check withheld
approval despite a similar estimate. The first evaluation included cold startup.
These single timings share one process and cannot establish speedups or isolate
memory use per configuration.

## Matched input comparison

Run `python benchmarks/input_formats.py` with each installed build. The same
30,000 simulated decisions, 10,000 users, four features, six actions, two metrics
and two segment columns produced the following file-read and evaluation times.
This includes report conversion and excludes file generation and storage.

| Format | Batch rows | Bytes | PyPI 2.10.2 seconds | Local wheel seconds |
|---|---:|---:|---:|---:|
| CSV | 16,384 | 8,374,245 | 3.067 | 3.937 |
| Parquet | 4,096 | 3,790,074 | 0.769 | 0.988 |
| CSV | 4,096 | 8,374,245 | 0.797 | 0.927 |
| Parquet | 16,384 | 3,790,074 | 0.476 | 0.827 |

All eight approved. Both metric estimates and their endpoints matched exactly
across formats and builds at fixed batch size. Initially comparing across batch
sizes at absolute tolerance 1e−10 failed in both builds. The ridge model scales
features on its first batch. The largest change across sizes was 5.24e−8.
Preserve the original input order and batch settings when reproducing borderline
results. The first measurement includes cold initialization. Every local time
was slower in this single sequence with coverage workers running concurrently.
After the coverage run, two more runs per build in local/public/public/local order
gave CSV 16,384 times of 3.215/1.622/3.738/2.454 seconds and Parquet 16,384
times of 0.399/0.372/0.369/0.261 seconds. At 4,096 rows the CSV times were
0.546/0.670/0.540/0.480 and Parquet 0.464/0.321/0.435/0.530 seconds.
The smaller Parquet batches were slower on both local repeats. Other differences
changed direction. With two repeats per build and no isolated CPU, the evidence
is insufficient to attribute these differences to a code change.
