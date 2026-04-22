# trajdata 代码修改记录

## 2026-04-09

### 1. `src/trajdata/caching/df_cache.py`

**修改**: 初始化 `_transf_mean` 和 `_transf_rotmat` 属性

**原因**: `reset_obs_frame()` 方法中未初始化这两个属性，导致 `_transform_pair()` 访问时报 `AttributeError`

**触发条件**: SinD 数据有 extent 列（length/width/height），仿真时调用 `get_value()` 获取 extent 值，进而调用 `_transform_pair()`

```python
# 第261-267行
def reset_obs_frame(self) -> None:
    self._obs_frame = None
    self._obs_rot_mat = None
    self._transf_mean = None      # 新增
    self._transf_rotmat = None    # 新增
```

---

### 2. `examples/SinD_sim_example.py`

**修改**: 基于 nuScenes 示例适配 SinD 数据集

**功能**:
- 使用 SinD 数据集进行开环仿真测试
- 输出结构化目录：scenes/ stats/ summary/
- 保存轨迹可视化 PNG 和统计图表
- JSON 格式汇总指标

---

## 2026-04-08

### 1. `src/trajdata/dataset.py`

**修改**: 添加 `cache_maps` 参数兼容性检查

**原因**: SinD 的 `cache_maps` 有 `scene_tags` 参数，其他数据集没有，导致 TypeError

```python
# 第4行添加
import inspect

# 第322-337行修改调用逻辑
sig = inspect.signature(env.cache_maps)
if 'scene_tags' in sig.parameters:
    env.cache_maps(..., scene_tags=matching_datasets)
else:
    env.cache_maps(...)
```

---

### 2. `nuscenes/map_expansion/map_api.py` (第三方库)

**修改**: matplotlib 样式名称

**原因**: matplotlib 新版本 seaborn 样式名称格式变化

```python
# 第32行
plt.style.use('seaborn-v0_8-whitegrid')  # 原为 'seaborn-whitegrid'
```

---

### 3. `examples/sim_example.py`

**修改**: nuScenes 数据路径

```python
data_dirs={"nusc_mini": "/data/nuScenes"}  # 原为 "~/datasets/nuScenes"
```

---

## 待修复问题

**SinD 多位置缓存 Bug**: 缓存一个位置后，其他位置无法加载

- **临时方案**: 删除 `~/.unified_data_cache/sind/` 重新缓存
- **根因**: `src/trajdata/dataset.py` 第284行 `all([])` 返回 True