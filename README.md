# 仿真步长怎么选？ · MuJoCo timestep study

给倒立摆控制器做批量回放。每条轨迹长 2 秒，允许滑块位置相对细步长参考解的均方根误差不超过 1 mm。在这四档步长里，**5 ms 最快达标**。每条轨迹用时 2.95 ms，位置误差 0.880 mm。改成 10 ms 虽然只用 1.78 ms，误差却增至 1.791 mm。

![倒立摆步长扫描，曲线同时显示轨迹耗时、位置误差和一毫米阈值](docs/accuracy.png)

[四档原始数据](results/accuracy.csv) · [时间对齐实现](bench/accuracy.py) · [回归测试](tests/test_grid.py) · [吞吐测试](bench/harness.py)

## 我修正了什么

原先先积分再存第一帧，10 ms 和 0.1 ms 两条轨迹起点就相差 9.9 ms。现在先记录初始状态，按整数步数采样，每 10 ms 核对一次模拟器时钟，直到 2.00 s。两个数组必须在 **201 个相同时刻**一一对应。采样间隔不能整除或状态出现非有限值时，脚本停止。

| 步长 | 积分步数 | 滑块 RMSE | 转角 RMSE | 轨迹耗时中位数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 ms | 2,000 | 0.161 mm | 0.00165 rad | 12.40 ms |
| 2 ms | 1,000 | 0.339 mm | 0.00349 rad | 9.05 ms |
| **5 ms** | **400** | **0.880 mm** | **0.00903 rad** | **2.95 ms** |
| 10 ms | 200 | 1.791 mm | 0.01832 rad | 1.78 ms |

Windows · i7-14650HX · Python 3.12 · MuJoCo 4.0.1 CPU · RK4。参考轨迹步长为 0.1 ms。每档预热一次，取 7 次耗时中位数，包括新建状态、Python 控制输入和记录开销，不含 XML 编译。每步开始时采样正弦控制量并保持到步末，因此误差包含输入离散化影响。1 mm 是本例设定的预算，换控制信号或任务需要重测。

## 复现 / Reproduce

```bash
python -m pip install mujoco==4.0.1 numpy matplotlib
python -m unittest discover -s tests
python bench/accuracy.py --duration 2 --sample-dt 0.01 --repeat 7
python bench/plot_accuracy.py
python bench/harness.py --backend mujoco_cpu --envs 8,32,64 --steps 200 --repeat 3 --out results/cpu.csv
```

## 批处理吞吐 / Historical CPU benchmark

下面是仓库此前记录的独立吞吐实验，使用 2 ms 步长、恒定控制输入和不同批量。两个后端初始化分布有差异，不能用它比较积分精度。存档只有汇总图，默认的 `results/latest.csv` 是 dummy 后端的连通性样例。

![throughput](docs/throughput.svg)

| backend | envs | env-steps/s | steps/s | spread |
| --- | --- | --- | --- | --- |
| mujoco_cpu | 8 | 209,642 | 26,205 | 0.3% |
| mujoco_cpu | 32 | 212,040 | 6,626 | 1.5% |
| mujoco_cpu | 64 | 212,403 | 3,319 | 0.4% |
| mjx (cpu) | 8 | 316,572 | 39,572 | 1.9% |
| mjx (cpu) | 32 | 449,696 | 14,053 | 1.9% |
| mjx (cpu) | 64 | **522,129** | 8,158 | 2.1% |

MuJoCo 的 Python 循环在 64 个环境下约为 21 万环境步/秒，MJX 通过 JAX 批处理约为 52 万环境步/秒。两者均在 WSL2 的 CPU 上运行。图中吞吐量与上面单轨迹的 wall time 对应不同工作负载。

[MuJoCo 并行调度实验](https://github.com/cccjj55/mujoco-omp-rollout) · [仿真指标来源](https://github.com/cccjj55/sim-claims-ledger)

## License

MIT
