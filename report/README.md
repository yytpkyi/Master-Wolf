# master_wolf ｜ 两批独立的 AlphaArk 对照实验

下载仓库后用浏览器打开 HTML，数据已内嵌。GitHub 网页端可以直接阅读 [主推版本和对比表](../README.md) 与 [束宽实验全文](beam/report.md)。

## 第一批 · 四个检查点与 AlphaArk

[交互报告](release6/comparison.html) · [九张汇总表](release6/reports/) · [原始评测文件哈希](release6/hashes.txt)

每组 1,024 局，共 6,144 局，种子 930641000–930642023。五个压力组为 Wolf6 的 243、266、276、332 和 AlphaArk v0.4.0。第六组是 Wolf6-276 单人 20，935 局通关（91.31%），不参与压力排名。[243 专题报告](index.html) 使用同一批压力数据，不能重复计数。

两套策略共用战斗内核。Wolf6 运营取最高分，GPU 站位束宽 16。AlphaArk 使用发布版的自选、运营、层数和站位逻辑，Rust CPU 推理，关闭额外战斗搜索。比较结果同时受阵容选择与策略影响，无法单独归因于束搜索。击杀用时是战斗内时间，不能用于比较推理性能。

| 文件 | 内容 |
| --- | --- |
| [outcomes](release6/reports/outcomes.csv) | 全局通过率、交战胜率、伤害、击杀用时和前三输出占比 |
| [paired](release6/reports/paired.csv) | 同种子压力组配对差值与近似置信区间，用时差只比较双方均胜局 |
| [peaks](release6/reports/peaks.csv) | 可用局中的曾激活率，激活时的永久层数峰值与分位数 |
| [damage](release6/reports/damage.csv) | 上场、输出排名和伤害占比，尽量把召唤物归给主人 |
| [operator_usage](release6/reports/operator_usage.csv) | 自选、购买、任意来源获得、上场 |
| [courtyard](release6/reports/courtyard.csv) | 四合院成型、触发、前后回合变化 |
| [transfers](release6/reports/transfers.csv) | 转职及目标盟约激活 |
| [economy](release6/reports/economy.csv) | 商店等级、升级支出与远见收益 |
| [rounds](release6/reports/rounds.csv) | 各轮到达局数、商店和盟约成长 |

在项目根目录执行 `python report/release6/build.py` 可重建此报告。脚本读取九张 CSV、完成标志以及下方束宽报告内嵌的样式。评测原始哈希对应训练检查点与上游模型，发布用的精简权重请核对 [SHA256SUMS](../SHA256SUMS)。

## 第二批 · 276 束宽实验

[交互报告](beam/comparison.html) · [文字版](beam/report.md) · [成绩](beam/scores.csv) · [配对](beam/paired.csv) · [伤害](beam/damage.csv) · [汇总](beam/summary.json)

种子 884215730–884216753。三个配置各跑单人 20 和单人压力，每种模式 1,024 局，合计 6,144 局。两种束宽共享同一份 [276 权重](../wolf6-276.pt)。

| 配置 | 单人 20 完全通关 | 单人压力完全通关 |
| --- | ---: | ---: |
| Wolf6-276 束宽 16 | 927（90.53%） | 641（62.60%） |
| Wolf6-276 束宽 32 | 929（90.72%） | 639（62.40%） |
| AlphaArk v0.4.0 | 910（88.87%） | 527（51.46%） |

束宽翻倍在两种模式下各相差两局，方向相反。默认保留 16。两批实验种子不同，276 的成绩也会不同。AlphaArk 额外搜索的未完成实验未纳入。

**样本限制**　第二批的胜负统计完整。束宽 16 的逐干员伤害明细补采提前停止，三方共同明细只有单人 788 局、压力 741 局。不能按 1,024 局解释这些明细。
