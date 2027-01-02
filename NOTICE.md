# 来源与许可说明

本项目 Master-Wolf 建立在 [AlphaArk](https://github.com/Archettto/alpha-ark) 的工作之上。原网络参考 v0.3.0，整局复现使用 v0.3.1 源码基线及 Wolf 补丁。感谢原作者公开模型和模拟研究。

- `wolf/generator.py` 由上游 `training/train/gen/model.py` 精简，保留生成器和几何计算，省略旧训练入口和本模型不使用的地形表加载。运营与站位实现沿用上游模型结构并作了修改。衍生代码遵循 GPL-3.0-or-later，见 [许可证原文](upstream/LICENSE)。
- Wolf 的修改包括独立的特质编码器、多价值头、固定顺序束搜索、站位局部 PPO 和训练课程。发布时为独立运行移除了私有环境路径和旧格式导出接口。
- 五套 Wolf6 权重经过蒸馏、迁移与后续 PPO 更新，已去掉优化器状态。上游对其权重和评估报告标注 CC BY-NC 4.0，详见 [上游原始声明](upstream/NOTICE.md)。本说明不额外授予权重、报告或游戏数据的商业使用许可。
- 明日方舟、卫戍协议及相关角色和数据的权利归各自权利人所有。本项目与游戏官方无关联。上游原始声明中的目录及链接指其原仓库。

## Wolf243 整局复现

- [依赖与版本](engine243/README.md#引擎版本)列出各上游的具体提交。对 AlphaArk 和 [simcore](https://github.com/134820134820/Arknights-Stronghold-Rust) 的 Rust 修改按 GPL-3.0-or-later 提供。参见 [simcore 第三方说明](https://github.com/134820134820/Arknights-Stronghold-Rust/blob/a30fdd704a01a80d0e86f3965582a458f72502b5/THIRD-PARTY-NOTICES.md)。
- [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol) 提供基础数据与规则。外部状态接口基于 [bluenight258 的适配代码](https://github.com/bluenight258/arknights-stronghold-ai)。构建脚本从上游获取所需文件。外部源码、模型和数据仍受各自项目的许可和使用条件约束。

## Wolf6.4-328

[新版构建入口](engine328/README.md) 复用 engine243 的公共补丁，另附 [simcore v0.3.4](https://github.com/134820134820/Arknights-Stronghold-Rust/tree/12503a3a419ee7befe2ad137fba1c60e4403b67b) 的差分修改与 r8 数据校验值。上游 [第三方声明](https://github.com/134820134820/Arknights-Stronghold-Rust/blob/12503a3a419ee7befe2ad137fba1c60e4403b67b/THIRD-PARTY-NOTICES.md) 同样适用。由 Wolf 权重导出的 ONNX 沿用原权重的许可条件。
