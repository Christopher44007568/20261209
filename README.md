# 四路不均匀张量并行线性层

这是一个零第三方依赖的 Go 模块，实现四路、输出维不均分片的线性层前向、反向和结果汇聚。它使用确定性 `float64` 矩阵内核、变长分片通信模型和可复现的基准门禁，目标是在不改变数值结果的前提下，把朴素四路实现的通信时间降低至少 50%，并把单 rank 峰值工作集控制在单进程参考实现的 1.5 倍以内。

## 硬约束

- **四路不均分片**：默认形状 `Batch=256, Input=128, Output=4096`，分片宽度为 `[900, 1100, 800, 1296]`，偏移为 `[0, 900, 2000, 2800]`；也支持任意四个正整数分片。
- **逐元素一致**：前向输出、权重梯度、偏置梯度和输入梯度均与同一套确定性单进程有序参考实现做 `reflect.DeepEqual` 校验。相对于常见顺序累加的 `dX = dY @ W^T`，默认基准最大差为 `1.155e-14`，处于 float64 舍入范围。
- **通信收益**：默认工作负载下，解析通信模型从 `31.520 ms` 降到 `8.745 ms`，降幅 `72.26%`；按模型时长进行墙钟睡眠模拟后约为 `32.20 ms -> 9.19 ms`，降幅约 `71.5%`，门禁阈值为 50%。
- **内存预算**：默认配置单进程工作集估算为 `24.56 MiB`，最大 rank 峰值为 `30.19 MiB`，比值 `1.229x`，低于 `1.5x`。
- **门禁失败即非零退出**：`cmd/tpbench` 会检查精确一致性、常规顺序累加误差、通信降幅和内存预算；任何一项失败都返回退出码 1。

## 运行验证

```sh
gofmt -l tp cmd
go vet ./...
go test ./... -count=1
go test -race ./... -count=1
go run ./cmd/tpbench -iters 3

# 或直接运行完整检查（包含 race 和基准门禁）
./scripts/check.sh

make check
```

自定义形状和分片：

```sh
go run ./cmd/tpbench \
  -batch 128 -in 256 -out 2048 -iters 3 \
  -sizes 450,550,400,648 \
  -json-out artifacts/tp-benchmark.json
```

常用参数：`-batch`、`-in`、`-out`、`-iters`、`-sizes`、`-seed`、`-tolerance`、`-json`、`-json-out`、`-no-delay`。

## 实现结构

- `tp/matrix.go`：行优先矩阵、确定性乘法、转置反向核、偏置梯度、拼接和误差统计。
- `tp/partition.go`：四路连续不均分片、偏移、默认分片和参数校验。
- `tp/comm.go`：网络成本模型、通信报告、优化路径与朴素基线 profile、ring all-reduce 公式。
- `tp/memory.go`：单进程与各 rank 的确定性峰值工作集核算和 1.5 倍预算。
- `tp/linear.go`：`SingleProcessLinear` 参考层与 `ParallelLinear` 四路分片运行时。
- `tp/benchmark.go`：固定随机输入、正确性比对、通信/内存门禁和计时。
- `cmd/tpbench/main.go`：命令行基准、可读报告和 JSON 输出。
- `tp/*_test.go`：分片、矩阵核、前向/反向一致性、错误路径、通信、内存和端到端门禁测试。

## 并行语义

线性层定义为 `Y = XW + B`，其中 `X` 为 `[Batch, Input]`，`W` 为 `[Input, Output]`。四个 rank 按输出列连续切分 `W` 和 `B`：

1. 每个 rank 持有 `W_r` 的连续列分片和对应偏置，输入 `X` 复制到各 rank。
2. 前向各 rank 计算本地 `Y_r = XW_r + B_r`，再用变长 packed gather 按 rank 顺序拼接为完整 `Y`。
3. 反向将完整 `dY` 按同一偏移 scatter 到四个 rank；各 rank 计算本地 `dW_r = X^T dY_r`、`dB_r` 和 `dX_r = dY_r W_r^T`。
4. `dW_r`、`dB_r` 按列拼接为完整参数梯度；`dX_r` 是同一输入梯度的输出维分片贡献，按 rank 顺序做有序归约。
5. 优化通信使用精确变长段、单次 packed scatter/gather，以及 `2(R-1)` 步 ring all-reduce；朴素基线使用最大宽度填充、全量广播和根节点 gather/sum/broadcast。

当前运行时在单个 Go 进程内确定性模拟四个 rank 和通信成本；数据搬运是真实的矩阵切片/拼接，通信时间由同一带宽/延迟模型核算，并用可选睡眠给出墙钟模拟值。`tp.Transport` 风格的报告和 profile 已把通信阶段显式化，后续可将 `CommReport` 对应的执行替换为真实 TCP/Unix socket、MPI 或 NCCL 后端，而不改变数值内核和验收测试。

## 库接口示例

```go
package main

import (
	"fmt"
	"math/rand"

	"github.com/Christopher44007568/20261209/tp"
)

func main() {
	partition, err := tp.NewFourWayPartition([]int{900, 1100, 800, 1296})
	if err != nil {
		panic(err)
	}

	rng := rand.New(rand.NewSource(5008))
	weight := tp.NewMatrix(128, 4096)
	for i := range weight.Data {
		weight.Data[i] = rng.NormFloat64() / 11.3137
	}
	bias := make([]float64, 4096)
	for i := range bias {
		bias[i] = rng.NormFloat64() * 0.01
	}

	layer, err := tp.NewParallelLinear(128, 4096, partition, tp.DefaultLinkConfig(), weight, bias)
	if err != nil {
		panic(err)
	}

	x := tp.NewMatrix(256, 128)
	for i := range x.Data {
		x.Data[i] = rng.NormFloat64() * 0.5
	}
	upstream := tp.NewMatrix(256, 4096)
	for i := range upstream.Data {
		upstream.Data[i] = rng.NormFloat64() * 0.1
	}

	forward, err := layer.Forward(x)
	if err != nil {
		panic(err)
	}
	backward, err := layer.Backward(x, upstream)
	if err != nil {
		panic(err)
	}

	fmt.Printf("output=%dx%d comm=%.3fms dX=%dx%d dW=%dx%d\n",
		forward.Output.Rows, forward.Output.Cols, forward.Comm.TimeMS,
		backward.Grads.InputGrad.Rows, backward.Grads.InputGrad.Cols,
		backward.Grads.WeightGrad.Rows, backward.Grads.WeightGrad.Cols)

	report, err := tp.RunBenchmark(tp.DefaultBenchmarkConfig())
	if err != nil {
		panic(err)
	}
	fmt.Printf("pass=%v reduction=%.2f%% memory_ratio=%.3f\n",
		report.Pass, 100*report.CommReduction, report.Memory.Ratio)
}
```

也可以直接使用命令行生成结构化报告：

```sh
go run ./cmd/tpbench -json -json-out artifacts/tp-benchmark.json
```

## 本机验收记录

以下结果来自当前容器（Go `go1.27.4 linux/amd64`，20 CPU、15 GiB 内存）的一次完整运行：

| 检查 | 结果 |
|---|---|
| `gofmt -l tp cmd` | 无输出 |
| `go vet ./...` | 通过 |
| `go test ./... -count=1` | `tp` 包全部测试通过，约 0.95 s |
| `go test -race ./... -count=1` | 通过，约 21 s |
| `./scripts/check.sh` | 退出码 0，基准输出 `RESULT: PASS` |
| 精确一致性 | 前向、`dW`、`dB`、`dX` 均与单进程有序参考 `DeepEqual` |
| 常规顺序累加偏差 | `max |dX_block - dX_sequential| = 1.155e-14` |
| 通信时间降幅 | 模型 `72.26%`；墙钟模拟约 `71.5%`，均高于 50% |
| 峰值内存比 | `1.229x`，低于 `1.5x` |

结构化数据保存在 `artifacts/tp-benchmark.json`。通信耗时是确定性网络模型和模拟延迟结果，不声称等同于真实四机/四 GPU 网络；数值内核、分片顺序、通信阶段和门禁条件均由仓库内测试固定，接入真实通信后端时可直接复用同一套正确性与预算测试。
