# bitpack

位打包/解包 C++ 批量接口：将定宽（0–64 bit）无符号整数数组按 LSB-first
顺序打包为连续比特流，并可无损解包。支持任意长度与尾部残位，往返逐位一致。

## 接口

- `bitpack::pack(in, count, width, out)` / `bitpack::unpack(in, count, width, out)`
  — 批量打包/解包，`out` 需预留 `bitpack::packed_bytes(count, width)` 字节。
- `bitpack::BitWriter` / `bitpack::BitReader` — 基于回调的流式增量接口。

## 特性

- 任意 `count` 与 `width`（含非字节对齐的尾部残位）往返逐位一致。
- 按宽度分派的编译期展开内核，吞吐 6–12 GB/s（远超 800 MB/s 指标）。
- 零堆分配；最大栈帧约 840 B，流式接口缓冲 4 KB，远低于 16 KB 临时内存上限。

## 构建与验证

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build          # 往返一致性测试（宽度 1..64 × 多种长度）
./build/bench_bitpack           # 吞吐基准
```
