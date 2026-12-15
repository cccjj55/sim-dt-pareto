# MuJoCo timestep benchmark

This benchmark compares runtime and trajectory error for a two-second inverted pendulum simulation. Of four RK4 timesteps, **5 ms** gave the shortest runtime within a 1 mm slider error budget. The median wall time was 2.95 ms per trajectory, with 0.880 mm root mean square error (RMSE).

![Runtime and slider error for four timesteps, with a 1 mm error threshold](docs/accuracy.png)

[Reproduce the sweep](#reproduce-the-sweep) · [Raw measurements](results/accuracy.csv) · [Time alignment](bench/accuracy.py) · [Grid tests](tests/test_grid.py) · [Throughput harness](bench/harness.py)

## Accuracy and runtime

| Timestep | Steps | Slider RMSE | Hinge RMSE | Median wall time |
| ---: | ---: | ---: | ---: | ---: |
| 1 ms | 2,000 | 0.161 mm | 0.00165 rad | 12.40 ms |
| 2 ms | 1,000 | 0.339 mm | 0.00349 rad | 9.05 ms |
| **5 ms** | **400** | **0.880 mm** | **0.00903 rad** | **2.95 ms** |
| 10 ms | 200 | 1.791 mm | 0.01832 rad | 1.78 ms |

The 10 ms step reduced runtime to 1.78 ms but exceeded the error budget. The 1 mm limit applies to this example. Repeat the sweep for a different task or control signal.

### Time alignment

Sampling after the first step shifted the 10 ms trajectory by 9.9 ms relative to the 0.1 ms reference. The benchmark now records the initial state, advances by integer step counts and checks the simulator clock at each sample. The two trajectories must match at **201 timestamps**, spaced 10 ms apart from 0 to 2 s. The script rejects nonfinite states and timesteps that do not divide the sampling interval evenly.

### Measurement conditions

Windows, Intel Core i7-14650HX, Python 3.12, MuJoCo 4.0.1 on CPU. Each timing is the median of seven runs after one warmup. Timing includes state allocation, Python control input and recording. XML compilation is excluded. The controller samples a sinusoid at the start of each step and holds it constant until the next step, so the error also includes input discretization.

## Reproduce the sweep

```bash
python -m pip install mujoco==4.0.1 numpy matplotlib
python -m unittest discover -s tests
python bench/accuracy.py --duration 2 --sample-dt 0.01 --repeat 7
python bench/plot_accuracy.py
python bench/harness.py --backend mujoco_cpu --envs 8,32,64 --steps 200 --repeat 3 --out results/cpu.csv
```

## Historical CPU throughput

A separate WSL2 CPU benchmark used a fixed 2 ms timestep, constant controls and varying batch sizes. The backends used different initial state distributions, so these timings cannot establish relative integration accuracy. The historical run has only a summary plot. The bundled `results/latest.csv` is a dummy-backend smoke test.

![Batch throughput for the MuJoCo Python loop and MJX on CPU](docs/throughput.svg)

| backend | envs | env-steps/s | steps/s | spread |
| --- | --- | --- | --- | --- |
| mujoco_cpu | 8 | 209,642 | 26,205 | 0.3% |
| mujoco_cpu | 32 | 212,040 | 6,626 | 1.5% |
| mujoco_cpu | 64 | 212,403 | 3,319 | 0.4% |
| mjx (cpu) | 8 | 316,572 | 39,572 | 1.9% |
| mjx (cpu) | 32 | 449,696 | 14,053 | 1.9% |
| mjx (cpu) | 64 | **522,129** | 8,158 | 2.1% |

At 64 environments, the MuJoCo Python loop reached 212,403 environment steps per second. MJX with JAX batching reached 522,129. These batch rates and the single-trajectory timings above describe different workloads.

[MuJoCo parallel rollout benchmark](https://github.com/cccjj55/mujoco-omp-rollout) · [Benchmark evidence](https://github.com/cccjj55/sim-claims-ledger)

## License

MIT
