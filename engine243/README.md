# Wolf6-243 整局推理与规则复现

`wolf6-243.pt` 包含运营、站位网络参数。**调用者必须提供本轮的状态和动作历史**。Rust 负责生成可选动作、可见输入与合法格。默认用 PyTorch 推理，也可以使用 [Wolf243 ONNX 包](../onnx243/README.md)，给 `run.py` 和 `check.py` 追加 `--onnx 解压目录`。两条路径都保留固定顺序束搜索。

## 从仓库根目录运行

需要 Python 3.10 或 3.11、Git、稳定版 Rust 工具链（含 Cargo 和本机链接器）、Node.js 22 或 24。首次构建需要联网获取固定版本的源码、数据和依赖。建议在虚拟环境内执行。

```bash
python -m pip install -r requirements.txt
python engine243/build.py -j 3
python engine243/check.py
python engine243/run.py --mode solo --seed 930641000
python engine243/run.py --mode pressure --seed 930641000 --output pressure.jsonl
```

- `solo` 为单人难度 20。压力模式 `pressure` 使用联机深渊规则，三名模拟队友参与占牌和选取，不提供领袖或核心伤害。本方独自面对四人血池。普通关启用三份兜底波次。
- 两种模式都使用复奏、[固定技能与模组](player.json)、束宽 16。候选池中保留三个自选配置，评测只选可用的莫菲丝、维什戴尔，禁用时不拿赤刃明霄陈补位。
- 默认 CPU 单线程。可指定 `--device cuda`、`--threads 2`、`--beam 16`。例如追加 `--games 1024` 会从指定种子起逐局执行。每局打印种子、回合数、运营决策数、站位次数，以及实际到达的领袖和隐秘核心的击败结果、伤害占比和秒数。输出文件须使用新文件名，每行一个 JSON 对象，含 `rounds`。
- 这是单进程推理参考实现。历史批量评测使用 Rust 原生运营推理和 GPU 站位。不同推理后端的浮点误差可能改变相近动作的排序。不能由一次运行推断整批胜率。
- 构建目录为 `engine243/.work`，不提交缓存。已安装后推理无需联网。更换仓库位置后重新构建，Rust 会嵌入部分数据路径。更换上游版本时请用全新目录。仅重新生成数据可用 `--only data`，仅编译可用 `--only code`。`--offline` 仅控制 Cargo 的网络访问。

## 243 的动作规则

| 状态 | 处理 |
| --- | --- |
| 仍能合法上场一名待部署干员 | 删除结束动作。需同时满足名额、地形和落点约束。 |
| 有空名额但无合法落点 | 不生成该上场动作，空名额本身不会屏蔽结束。 |
| 本轮主动上场过 | 通过 `fielded` 中的 UID 屏蔽主动撤下。 |
| 本轮先撤下 | 可以再上场。243 没有 Wolf6.1 的双向限制。 |
| 待部署区已满 | 仅给可见、有归属且有合法落点的召唤物生成临时上场动作。该动作不参与上述干员结束掩码的判断。 |
| 隐藏溢出 | 隐藏干员和装备不作为可见操作对象。引擎继续处理合成、补位和清理。 |
| 装备替换与换策略道具 | 满装备的替换候选带被替换槽位。屏蔽会更换策略的道具的购买和使用。 |

从 [共享动作和编码函数](alpha/src/wolf_decision.rs) 的 `prep_choices`、`policy_observation`、`encoded_joint_state` 开始读。底层枚举在 [cands.rs 补丁](alpha/src/econ/cands.rs.patch)，站位在 [placement.py](../wolf/placement.py)。固定顺序是地面、高台，再按所属干员顺序和召唤物 ID 处理召唤物。待部署干员只提供上下文。临时部署的落点由规则给出，最终可学习的召唤物由站位网络参与决定。没有回收空间的召唤物受原位限制，不能任意拖动。规则放置及特殊落点约束保留在 Rust 代码中。Node.js 用于准备表格，对局不会自动切到 JS 战斗模拟。

`check.py` 直接请求编译出的编码器并检查动作集合、上下场方向、临时部署、无合法格、满栏和站位，再对渡桥、白铁、Mon3tr 与三个自选的普通及精锐形态执行普通关和领袖关审计。可在[检查代码](check.py)中查看输入样例。

## 外部程序接口

```bash
python -X utf8 -u engine243/run.py --stdio --mode solo
```

每行一条 UTF-8 JSON。先发 `{"op":"status"}` 查询版本，发 `{"op":"catalog"}` 查看可用名称。正常返回 `{"result":...}`，失败返回 `{"error":...}`。标准错误流用于诊断。联机深渊局面使用 `--mode pressure`。

- `rank` 输入当前可见局面，输出按 logit 降序排列的合法运营或奖励动作。`card` 用于悬赏卡。通过 `fielded` 传本轮上场 UID，下一轮清空。调用方负责保留真实的空槽、UID 和动作历史。外部程序若只支持部分动作，须明确说明差异。
- `layout` 返回最终干员和召唤物位置。传 `field_uid` 可只查询临时部署。坐标为左下角起算的 `[x,y]`，范围 7×4。`wave.counts`、`wave.routes` 和 `wave.template` 表示已知敌人和路线，未提供时不会预知隐藏波次。
- 完整字段见编译后的 `.work/run/alpha/engine/src/wolf_live.rs`。该接口只处理调用方提供的状态，不读取、识别或操作游戏客户端。

## 引擎版本

[构建脚本](build.py)固定了各项目的提交及外部资源校验值。修改以补丁和新增源码提供，应用后按 [sources.json](sources.json) 校验。补丁以固定上游为基准，包含为兼容历史接口所需的回移。

| 来源 | 用途 |
| --- | --- |
| [AlphaArk 48cda56](https://github.com/Archettto/alpha-ark/tree/48cda56acf9d1679130f1b853212dd436e85515c) | 运营、数据导出工具和 Rust 环境基线。另需 v0.3.0 发布的运营与站位参考资产初始化表和编码器，最终动作由 Wolf 选出。 |
| [simcore 0.3.1](https://github.com/134820134820/Arknights-Stronghold-Rust/tree/a30fdd704a01a80d0e86f3965582a458f72502b5) | 使用 r4 的 `data/battle.json`。本项目的[修改](simcore)包括按敌人 ID 处理部分生成敌人的倍率、兜底记录、按来源统计叠层，以及可选的按需加载。涉及 8 个 Rust 文件与 1 个 Cargo 配置。 |
| [Stronghold-Protocol 3af8a38](https://github.com/sganggs/Stronghold-Protocol/tree/3af8a386d5d6c1a2d7c74d7e288ac575b69b7ffa) | 叠加 AlphaArk 的数据和规则补丁，生成 V3_1_1 账号表。 |
| [外部状态适配基础代码](https://github.com/bluenight258/arknights-stronghold-ai/blob/cac8e81e3c73ca9e0bd115129727954f91d5cc0e/stronghold_maa/alphaark/alphaark_cpu.rs) | 只取固定版本的编码器源文件，应用 [Wolf 接口补丁](live.patch)。 |

适用范围为 Wolf6-243 推理与评测。源码中可见共用的训练课程接口，运行入口没有开启它们。来源及许可详见 [NOTICE.md](../NOTICE.md)。
