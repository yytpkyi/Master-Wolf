# Wolf6.4-328 整局推理与复测

在仓库根目录操作。保留 `engine243/`，新版会读取其中的公共源码补丁，但使用独立的 `engine328/.work`，无需先编译旧版。首次构建需要联网、Python 3.10 或 3.11、Git、稳定版 Rust 和系统链接器、Node.js 22 或 24。建议为项目创建独立虚拟环境。

```bash
python -m pip install -r requirements.txt
python engine328/build.py -j 3
python engine328/check.py
python engine328/run.py --mode solo --seed 930641000
python engine328/run.py --mode pressure --seed 930641000 --games 2 --output wolf328.jsonl
python engine328/run.py --mode pressure --seed 930641000 --games 2 --baseline243 --output wolf243-r8.jsonl
```

- `solo` 运行单人难度 20。`pressure` 运行联机深渊，三名模拟队友抢牌、不参战，玩家独自面对四人血量的领袖和隐秘核心。两者均为 18 血、关闭兜底、束宽 16。
- 默认 PyTorch CPU。可加 `--device cuda`，也可按 [ONNX 说明](../onnx328/README.md) 使用 `--onnx 解压目录` 做 CPU 推理。后者只需 NumPy 和 ONNX Runtime。基线模式请指定 243 的 ONNX。运行时请为每次 `--output` 指定新文件。
- 复测完整种子范围可将上述两条压力命令改为 `--games 1024`。输出为逐回合 JSONL，可查 `sameReturns`、`refill2A` 和 `original`。这是单进程参考实现。原报告使用批量调度和原生运营推理，浮点舍入、同分排序或调度差异可能使单局分叉。[存档与汇总复算](../report/ark04/) 不需要跑模拟。

## 从外部局面调用

`python engine328/run.py --stdio --mode pressure` 沿用 [243 的 JSONL 格式](../engine243/README.md)。先请求 `{"op":"status"}`，检查 `update=328`、`policyAbi=wolf-v4`、`refillPolicy=2A-v1` 和 `beam_width=16`。按当前可见状态传入真实 UID、空槽、装备、召唤物归属、可用地形与敌人预览。

1. 每次休整清空两组 UID。常规 `rank` 传 `fielded` 和 `benched`，分别记录本轮已成功上场和已成功撤下的干员。前者不能再撤下，后者不能主动回场。按 UID 记录，合成出现新 UID 时不按名字继承。
2. 还有常规合法上场动作时屏蔽结束。运营结束后，用同一局面再次 `rank`，附 `"refill":true`。此时放宽回场限制，仅对可上场的手牌干员打分。每次成功上场后刷新局面，保持补员阶段，直到返回 `end`。不能重新买卖或撤下，也不强塞临时召唤物。
3. 确定人员后执行 `layout`。实际程序应遵守自身的观察能力和时间限制。该接口不负责操作客户端。

`--baseline243` 只供离线对比。它保留主动上场后不能撤回、撤回后可以主动回场的规则，关闭 2A。老适配器继续使用 `engine243/run.py`。

## 构建与修复

[构建脚本](build.py) 固定 AlphaArk、Stronghold-Protocol、外部编码桥及 [simcore 0.3.4](https://github.com/134820134820/Arknights-Stronghold-Rust/tree/12503a3a419ee7befe2ad137fba1c60e4403b67b) 的提交，并校验 r8 数据包、战斗数据及 [修改后源码摘要](sources.json)。`--only code` 和 `--only data` 可分别重建。离线选项只限制 Cargo，首次仍需获取其他上游文件。

- [战斗内核补丁](simcore/crates/engine/src/) 包括围栏位移与生命周期修复、子怪生成时按自身配置取血攻倍率并保留相对血量修正。
- [领袖计时](alpha/src/wolf_battle.rs.patch) 按内核单帧时长和战斗时间倍率计算掉血及耗时，去掉固定 30 FPS 的假设。
- [运营与规则差分](alpha/src/) 和 [补员逻辑](alpha/src/refill.rs) 与权重配套。保留公共的可见信息过滤、骰子购买与使用限制、装备替换和召唤物规则。账号及养成见 [player.json](player.json)、[account.py](account.py) 和 [环境参数](run.py)。
- 包含复现公开权重决策和整局模拟所需的修改。未附带上游游戏数据、二进制、私人训练环境或优化器状态。
