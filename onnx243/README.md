# Master-Wolf · Wolf6-243 ONNX

[下载 wolf6-243-onnx-v1.zip](https://github.com/yytpkyi/Master-Wolf/releases/download/wolf6-243-onnx-v1/wolf6-243-onnx-v1.zip) · [对应源码](https://github.com/yytpkyi/Master-Wolf/tree/wolf6-243-onnx-v1) · [Rust 输入和动作约定](https://github.com/yytpkyi/Master-Wolf/blob/wolf6-243-onnx-v1/engine243/README.md)

本包从公开的 `wolf6-243.pt` 导出，只含第 243 次更新。运营和站位各一张图，使用 ONNX opset 18。两张图均保留价值和胜率输出，特质表已在导出时计算。没有额外的阵型评分器。

## 一分钟验证

解压后在含有 `runtime.py` 的目录执行下面的命令。示例使用已经编码好的局面，无需 PyTorch、Rust 或游戏客户端。

```bash
python -m pip install numpy onnxruntime
python runtime.py
```

束宽 16、32 应都选择索引 1 的运营动作，站位输出 `tiles=[5,1]` 和 `dirs=[1,1]`。包内 `SHA256SUMS` 用于核对各文件，`manifest.json` 记录输入输出的名称、类型和动态维度。

## 接入模型

```python
import json
from pathlib import Path
from runtime import Policy

case = json.loads(Path("example.json").read_text(encoding="utf8"))
model = Policy(".", threads=1)
logits, value, wins = model.score(case["economy"])
action_index = int(logits.argmax())
plan = model.layout(case["layout"], width=16)
print(action_index, plan)
```

- `economy.onnx` 对 Rust 按原顺序提交的候选打分。输入为 `ids[B,R,12]`、`floats[B,R,32]`、`pointers[B,A,2]`、`actions[B,A,10]`、`dynamic[B,A,92]`。示例每次送一个局面，R 为观测行数，A 为候选数。返回的动作索引对应原候选位置。
- `placement.onnx` 对一步摆放打分。`Board` 构造地形、敌人、召唤物归属和当前站位等输入。每个前缀的 `selected` 指示下一个待摆棋子，`legal` 指示合法落点和朝向。有效索引为 `格子索引 * 4 + 方向索引`。`Policy.layout` 在图外做固定顺序束搜索，返回按原槽位排列的 `tiles`、`dirs`。如无合法完整布局，返回原始位置交由引擎处理。
- 两个胜率头输出领袖和隐秘核心的 logits，分别取 sigmoid 得到预测概率。模型需要 `wolf-v4` 编码。游戏截图、未编码的面板数据、任意其他版本的词表都不能直接输入。
- 上下场限制、装备替换、隐藏区、召唤物和结束动作的候选规则由引擎提供。243 允许本轮先撤下再上场，主动上场后不能主动撤下。还有合法上场干员时屏蔽结束。本包不改变这些规则。
- 使用固定读取 `.pt` 的外部适配器时，仍应按该适配器说明安装。只有显式调用 ONNX 接口或传入下述启动参数，才会使用本包。

## 整局推理

检出本版本的 Master-Wolf 源码，按引擎说明准备 Rust、Node.js 和数据。在仓库根目录将下载包解压到 `models/wolf243`，使 `models/wolf243/economy.onnx` 存在。已经完成同版本构建时可以略过第一步。

```bash
python engine243/build.py -j 3
python engine243/check.py --onnx models/wolf243
python engine243/run.py --onnx models/wolf243 --mode solo --seed 930641000
python engine243/run.py --onnx models/wolf243 --mode pressure --seed 930641000
python engine243/run.py --onnx models/wolf243 --stdio --mode solo
```

`--onnx` 使用 ONNX Runtime 的 CPU 后端，支持 `--beam` 和 `--threads`。省略该参数仍走原 PyTorch 路径。压缩包不分发游戏数据、Rust 可执行文件、训练状态或其他版本的权重。

## 从源码重新导出

发布时在独立环境使用 PyTorch 2.7.1、NumPy 1.26.4、ONNX 1.17.0 和 ONNX Runtime 1.19.2。以下命令从仓库根目录运行。整局校验要求已经构建好 243 引擎。

```bash
python onnx243/export.py engine243/.work/onnx243
python onnx243/verify.py engine243/.work/onnx243 --games 2
python onnx243/pack.py engine243/.work/onnx243
```

发布前以种子 930641000 和 930641001 各跑单人 20 与单人压力，束宽 16。两条路径的 1,323 次运营首选、60 个最终布局及 518 个站位前缀的选择和合法掩码全部一致，包括 16 次召唤物摆放。该检查覆盖这四局。其他局面中，浮点误差和同分排序仍可能改变选择。

本项目基于 [AlphaArk](https://github.com/Archettto/alpha-ark)。代码和权重的来源、许可及署名见包内 `NOTICE.md`、`upstream/NOTICE.md` 和 `upstream/LICENSE`。
