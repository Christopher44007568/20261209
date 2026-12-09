# rust_indexio — Rust 索引采集（gather）与散布（scatter）组件

零依赖的 Rust 批处理索引组件，通过 C ABI（`cdylib` + `ctypes`）向 Python
批量提供**读取（gather）**、**写入（scatter）**和**重复索引合并**能力。

## 语义约定（与参考实现逐位一致）

- **负索引**：与 Python/NumPy 一致，`-1` 表示最后一个元素，`-n` 表示第一个。
- **越界整批拒绝**：所有索引先校验、后执行；只要一个索引越界，整批操作失败，
  目标数组保持字节级不变（原子性，无部分写入）。
- **重复写入稳定合并**：同一位置被多次写入时按批次顺序 **last-write-wins**，
  最终值唯一且确定，同一位置不可能出现互相冲突的最终值；不会静默丢写。
- **零长度批次**：合法且结果确定——gather 返回空数组，scatter 为空操作。
- 元素类型：有符号 64 位整数 `i64`（`array('q')`）与双精度浮点 `f64`
  （`array('d')`）；索引统一为 `i64`。

## 目录结构

```
rust_indexio/          Rust crate（cdylib/rlib/staticlib，无第三方依赖）
  src/core.rs          泛型 gather/scatter 引擎与归一化/校验
  src/ffi.rs           C ABI 入口（i64/f64 各一套）
  src/error.rs         稳定状态码
  src/bin/bench.rs     原生 Rust 性能基准（cargo run --bin bench）
  tests/               FFI 契约测试
indexio/               Python 包
  _native.py           ctypes 绑定，缺失时自动 cargo build --release
  core.py              gather / scatter / merge_duplicates 公共 API
  reference.py         纯 Python 参考实现（对拍基准）
tests/test_indexio.py  随机化对拍与边界测试
bench/benchmark.py     100 万操作的时延与内存基准
scripts/               build_rust.sh、check.sh
```

## 快速开始

```bash
./scripts/build_rust.sh          # 或让 Python 包首次导入时自动构建
python3 -m unittest discover -s tests -v
python3 bench/benchmark.py
```

```python
import array
from indexio import gather, scatter, merge_duplicates

source = array.array("q", [10, 20, 30, 40])
print(gather(source, array.array("q", [0, -1, 2])))   # array('q', [10, 40, 30])

target = array.array("q", [0, 0, 0, 0])
scatter(target, [3, 3, -1], [7, 8, 9])                # 重复索引 -> 最后写入 9
print(target)                                          # array('q', [0, 0, 0, 9])

print(merge_duplicates(4, [0, 0, -1], [1, 2, 3]))      # {0: 2, 3: 3}
```

任何支持缓冲区协议的对象（`array.array`、NumPy ndarray、`memoryview`）以及
普通 list/tuple 均可作为输入；越界时抛出 Python 内建 `IndexError`。

## 性能与内存

`bench/benchmark.py` 在本机对每批 1,000,000 个索引操作实测（取多次最优）：

| 操作 | 实测时延 |
| --- | --- |
| gather i64 / f64 | 约 6–8 ms |
| scatter i64 / f64 | 约 3–5 ms |
| scatter 全部重复（最坏合并） | 约 2–3 ms |

均优于 **25 ms / 100 万操作** 的要求。引擎采用前向顺序扫描，重复合并无需
任何辅助缓冲——`indexio_scratch_bytes` 恒为 0，即除调用方输出数组外
**额外内存为 0**，远低于“不超过输出数组 1.5 倍”的预算（允许的 0.5 倍余量
内仍有充足空间，供将来做有界重排优化而不破坏顺序语义）。

## 设计说明：有界重排为何不影响结果

需求允许用有界重排换取吞吐，但要求顺序稳定。当前实现选择顺序扫描，原因是
其本身已满足时延预算且天然保持写入顺序；引擎把“校验”与“执行”拆成两个阶段，
保证越界原子拒绝。若未来引入分块/重排，只需要在每个块内维持顺序并对跨块的
同一位置按批次序号决胜，last-write-wins 的外部可观察结果保持不变。
