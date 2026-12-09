# Stable Cluster Identity

面向持续到达向量的纯 Python 在线聚类组件。它把**样本身份、簇身份和结构谱系分开保存**：普通到达只做一次增量分配，绝不全局重标旧样本；合并保留最老簇 ID 作为幸存者并把旧 ID 变成可解析别名；拆分让包含原始锚点的子组继承原簇 ID，其余子组获得新 ID 和父子谱系。

零第三方依赖，仅使用 Python 标准库；要求 Python 3.10+。

## 需求对应

| 原始约束 | 实现与验证 |
| --- | --- |
| 持续到达向量 | `StableClusterer.add(vector, sample_id=...)` 增量维护簇计数、和、平方和与质心；也提供 `update()` / `OnlineClusterer` 别名 |
| 输入换序后旧样本不漂移 | 调用方为样本提供稳定 `sample_id`；普通 `add()` 不重分配已有样本。验收用 8 簇 × 64 个、dim=32 的数据比较 1 次原序和 8 次随机换序，`partition_signature()` 得到完全相同的分组 |
| 合并后身份稳定 | `merge_clusters()` 以 `(出生序号, ID)` 选择最老簇为幸存者；源簇 ID 写入别名表，`resolve_cluster_id()` 和 `labels()` 仍能解析；样本的 `original_cluster_id` 保留首次归属 |
| 拆分后身份可追踪 | `split_cluster(k=...)` 使用确定性最远点种子 + Lloyd；含原锚点的子组继承原 ID，其他子组得到新 ID，`ClusterInfo.parent_id`、`children` 和 lineage event 记录关系 |
| 更新延迟低于 50 ms | 典型验收配置 dim=128、32 个稳态簇、2000 次更新：p50 `0.097 ms`、p99 `0.219 ms`、max `1.854 ms`（本机 Python 3.14.4，最终报告）；单元测试另断言 p99 与 max `< 50 ms` |
| 常驻簇数 ≤ 历史峰值 1.2 倍 | `stats()` 维护 `active_clusters`、`historical_peak_clusters`、`peak_budget_limit`（整数上限按 `floor(peak × 1.2)`）；验收脚本构造峰值 20，合并到 4 后拆分重建到 24，恰好等于 `20 × 1.2` |

完整机器可读结果见 `artifacts/stable_cluster_validation.json`，由 `bench/validate_clustering.py` 生成。

## 快速使用

```python
from stable_clusters import StableClusterer

clusterer = StableClusterer(
    radius=2.2,          # 到当前簇质心的欧氏距离阈值
    metric="euclidean",  # 也支持 "cosine"
)

for sample_id, vector in stream:
    assignment = clusterer.add(vector, sample_id=sample_id)
    print(sample_id, assignment.cluster_id, assignment.action)

labels = clusterer.labels()                 # {sample_id: current_cluster_id}
info = clusterer.cluster_info("cluster-000001")
print(info.centroid, info.member_count, info.rms_distance)

result = clusterer.merge_clusters(["cluster-000001", "cluster-000002"])
print(result.survivor_id, result.merged_ids)

split = clusterer.split_cluster(result.survivor_id, k=2)
print(split.retained_id, split.child_ids)

print(clusterer.stats())
```

如果输入没有业务 ID，可为每条向量传入稳定内容 ID，或让组件生成 `sample-000001` 形式的到达 ID。换序复现实验必须使用同一组稳定样本 ID；仅比较裸向量时也可以用向量内容生成 ID，但重复向量会被视为同一样本。

## 身份语义

- **簇 ID 不可复用**：`cluster-000001` 这类 ID 在簇出生时分配，之后不会因为其他簇合并或拆分而改号。
- **普通到达不漂移**：新样本只选择一个当前活动簇并更新充分统计量；已有 `SampleRecord.cluster_id` 不会被最近邻扫描或质心移动自动改写。
- **合并是显式谱系转移**：多个活动簇合并时，最老簇继续作为当前身份；被合并 ID 进入 `_aliases`，所有查询通过 `resolve_cluster_id()` 归一化。样本的首次簇身份 `original_cluster_id` 永不改变。
- **拆分保留锚点延续**：拆分结果中包含簇出生锚点（通常是第一个成员）的子组继续使用原簇 ID；其余子组使用新 ID，并记录 `parent_id`。因此“原簇身份”不是被删除后重新编号，而是按确定性分组延续。
- **所有结构事件有序**：`lineage_events()` 返回出生、合并、拆分事件，事件序号唯一且单调，适合审计或外部状态同步。

## 阈值与适用边界

`radius` 是新向量到活动簇增量质心的距离阈值。默认欧氏阈值为 `0.5`，余弦阈值为 `0.25`；真实数据应按向量尺度和簇间间隔设置。验收数据使用明显分离的高斯簇，因此不同排列得到精确相同的划分。

对于高度重叠、连续渐变或任意密度的数据流，固定半径在线 leader 算法仍可能出现顺序相关边界；此时应把 `radius` 调大以避免孤立簇，或在批次边界调用 `split_cluster()` / `merge_clusters()` 做确定性维护。该组件的硬保证是**身份与谱系不被静默重算**，而不是在任意几何分布上承诺唯一的全局聚类最优解。

## 主要 API

`StableClusterer(radius=None, *, metric="euclidean", merge_radius=None, split_radius=None, min_split_size=8, auto_merge=False, auto_split=False, cluster_overhead=0.2, max_clusters=None)`

- `add(vector, sample_id=None) -> Assignment`：校验向量、分配或创建簇、增量更新统计；重复 `(sample_id, vector)` 幂等。
- `update(...)` / `observe(...)`：`add()` 的流式别名；`OnlineClusterer` 是 `StableClusterer` 的别名。
- `labels() -> dict[sample_id, cluster_id]`：返回经过合并别名解析的当前标签。
- `get_assignment(sample_id)`：返回单个样本的当前簇、首次簇和到当前质心的距离。
- `clusters() -> list[ClusterInfo]`、`cluster_info(cluster_id)`、`cluster_members(cluster_id)`：活动簇快照与成员。
- `merge_clusters(cluster_ids, *, reason="manual") -> MergeResult`：确定性合并并建立别名。
- `split_cluster(cluster_id, *, k=2, seed_sample_ids=None, seed_vectors=None, max_iterations=25) -> SplitResult`：确定性拆分；可显式指定种子。
- `resolve_cluster_id(cluster_id)`：沿合并别名链解析到当前活动簇。
- `lineage_events()`：有序出生/合并/拆分事件。
- `stats()`：样本数、活动簇数、历史峰值、比例、预算上限和更新延迟统计。
- `partition_signature(labels)`：忽略簇名字，返回排序后的成员集合签名，用于比较不同输入顺序的分区。

可选自动维护默认关闭，以保证单次 `add()` 的延迟可预测。启用 `auto_merge` / `auto_split` 后，每次到达最多触发一个结构操作；也可以在批次边界显式调用结构方法。`max_clusters` 是可选硬上限；达到上限且没有阈值内簇时，新向量会分配给最近活动簇而不是继续创建。

## 验证

```bash
python3 -m unittest discover -s tests -v
python3 bench/validate_clustering.py
python3 examples/quickstart.py
make test
make bench
```

测试覆盖 14 项：基础 ID 稳定性、旧标签不被后续到达改写、重复样本幂等、向量校验、余弦方向度量、硬簇上限路由、16 组随机换序 + 逆序分区一致、合并别名与原始身份、拆分锚点继承和父子谱系、单例拆分拒绝、120 步随机到达/合并/拆分模糊不变量、11 簇峰值的整数比例边界、20 簇峰值到 24 常驻簇的比例脚本、600 次更新 p99/max `< 50 ms`，以及 4 线程并发到达完整性。

验收脚本的延迟表为同一容器、同一确定性种子下的本机观测；单元测试中的性能断言使用保守阈值，避免在共享 CI 上因调度噪声误报。若要在目标机器复核，可重复运行基准并查看 JSON 中的 `p99_ms`、`max_ms` 和 `engine_historical_peak`。

## 目录结构

```text
stable_clusters/
  __init__.py      # 公共导出
  errors.py        # 异常类型
  types.py         # Assignment / ClusterInfo / LineageEvent 等值对象
  cluster.py       # 簇状态与增量充分统计量
  engine.py        # 在线分配、身份解析、合并、确定性拆分
tests/
  test_stable_cluster.py
bench/
  validate_clustering.py
examples/
  quickstart.py
artifacts/
  stable_cluster_validation.json
docs/
  design.md
```

## 复杂度与资源

设当前活动簇数为 `K`、向量维度为 `d`：

- 单次普通更新：`O(Kd)` 时间，`O(d)` 簇质心更新；不执行全局重标。
- 合并 `m` 个簇：移动成员与合并充分统计量，`O(N_m d)`，其中 `N_m` 为被合并样本数；旧 ID 别名解析为 `O(合并链长度)`，通常是常数级。
- 拆分一个 `n` 样本簇、`k` 子簇、`I` 次 Lloyd：确定性种子 `O(knd)`，迭代分配 `O(Iknd)`。
- 每个活动样本保存一份紧凑 `float` 向量和样本记录；簇统计只保存 `sum` 与 `sum_squares`。合并后源簇向量立即转移并清空，拆分后每组向量只保留在对应子簇中，因此活动簇内的原始向量总数不超过已到达样本数。
- 常驻簇数由活动字典长度精确统计；合并源立即从活动字典删除但保留历史对象和别名，不会把已合并簇重复计入常驻数量。

## 设计文档

更详细的身份状态机、确定性拆分和预算口径见 `docs/design.md`。

Repository initialized for 20261209.
