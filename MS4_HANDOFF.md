# MS4 handoff — start here

**MS4 可以直接开始，不需要等待 TIGER，也不需要 MS3 的训练权重。**

平台改变正则化或过滤规则后，应重新训练该防御设置下的 honest 和 intervention
模型。旧权重只用于可选的旧模型复核；把它直接当作新防御下的模型，或者只给部分条件
warm-start，会改变比较口径。

本次是 **code-only 交接**：不打包或下载数据/权重，不把数GB产物推入Git。
615组训练结果、20组质量验证、逐用户输出和全部权重仍完整保留在FASRC。
需要复查这些旧产物时再按需取用，开始MS4不以它们为前提。

## 已完成与边界

- 四核心模型615/615 fits，四模型×五训练seeds的质量验证20/20完成。
- KuaiRec三个目标、训练seeds0–4、heavy参与者、alpha1%/5%。
- SASRec位置比较：每人三次互动，start/random/end；另有syn_niche三个世界复核。
- 多物品：每人总预算六次，single×6 / category-related3×2 /
  category-disjoint popularity-matched3×2。相关物品不是semantic-ID前缀。
- 每条件K=1；目标/世界seed与训练seed分开；同一目标的成员和插入随机性固定；
  honest决定的更新预算在干预间相同。
- 主福利使用固定honest候选掩码和ideal-DCG；run-specific seen-mask仅作secondary。
- 615次代码fingerprint：
  a9d85c89642203e3da09424e82172f51ff10d7244186c3eb48112ccd2f7ef58e。
  MS3训练实现仍冻结；新MS4代码/结果用独立命名空间。

**TIGER不是MS4主线的依赖。** 原proposal允许保留其他四模型继续。
目前仅有轻量baseline和审查，没有prefix干预结果。旧0.10 gate没有校准；
同一checkpoint的beam40 NDCG20=.01138，全候选概率排名=.02790，
用户均衡popularity=.01920。这个单seed诊断不能证明TIGER失败或稳定个性化成立，
也不能与不同切分的其他模型直接排名。experiments/ms3_tiger_pilot.py是历史pilot，
不要把里面的原停止标签当成最终科学结论。

## 复用接口

- experiments/ms2_run.py：get_world、make_train_config、eval_world。
- experiments/ms3_suite.py：world_and_params、target_sets、make_condition、fit_model；
  manifest()展示完整已测策略集合。
- src/carec/recommenders/batched.py：BatchedTrainer、BatchedView、honest_budget。
- src/carec/interactions.py：InteractionLog、add_collective_events。
- src/carec/intervention.py：select_collective。
- configs/ms3_protocol.md：完整MS3口径；results/ms2/*/tuned.json：沿用的模型参数。

建议新建experiments/ms4_run.py、configs/ms4_*.yaml、results/ms4/。
不要直接调用默认写results/ms3/full_v1的run_task来保存MS4；不同defense必须有独立run ID。

## 最小MS4循环

1. 固定defense参数d（先做cfg.reg的网格最容易，再考虑基于可观测互动的filter）。
2. 在该d下训练honest和候选集体策略，记录曝光、目标福利、成员代价、整体福利与准确率。
3. 所有干预收益都相对**同一d下的honest**，不能复用其他正则化强度的control。
4. 根据明确写出的collective payoff选best response，再用platform payoff比较d。
5. 先报告有限网格中的best response；不能直接称作全策略空间均衡。

保持原honest的真实已看集合/候选与福利分母固定。过滤训练事件不等于用户从未看过；
尽量保持honest决定的更新预算跨d与策略一致。is_fake是模拟器真值，按它过滤属于oracle上界，
不是现实平台可观测的防御。固定held-out labels，不能在测试集上挑选defense。
记清payoff用组均值还是总和、altruism与regularization的不同符号。

已测540个干预条件中没有严格Pareto improvement；promotion不等于福利改善。
SASRec end可以保留为候选，但五seed区间较宽，不把单次pilot当最终结论。
分散预算会减少主目标得到的互动数；主目标下降不能推出所有相关受益者都更差。
alpha只测1%和5%、composition只测heavy，不能据此宣布全局critical alpha。
syn_niche用top-1福利，KuaiRec用unseen normalized DCG10，不混合绝对尺度。

## 环境与数据

记录环境：Python3.12.8、torch2.9.0+cu126。Linux/CUDA示例：
~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[dev]" -r requirements/ms3-core.txt
python -m pytest -q
~~~

把KuaiRec的big_matrix.csv、small_matrix.csv、item_categories.csv放到data/kuairec/。
也可以用新增的下载/预处理脚本（在计算节点运行，不训练模型）：
~~~bash
python experiments/ms3_prepare_data.py --download --prepare
~~~
来源：[官方KuaiRec](https://kuairec.com/)、
[Zenodo18164998](https://zenodo.org/records/18164998)。下载脚本核验官方MD5。
当前pos_threshold=2、cap=2、reveal_frac=.2、reveal_seed=0。
准备后honest日志980071条、评估1411×3327，三个目标log ID为5686、641、10003。
首次构建输入缓存/谱可能较慢，应在compute allocation准备。
这些数据定义改变时必须重建对应缓存。

## 连续GPU任务

examples/ms3_long.sbatch与experiments/ms3_launch_long.py提供固定12小时、
最多两卡的MS3复现模板。提交前改成自己集群的账号/分区，并在仓库根目录sbatch。
新启动器读取控制器实际时限，避免旧projected-end环境值导致约11分钟提前退出。
~~~bash
python experiments/ms3_launch_long.py --self-test
sbatch examples/ms3_long.sbatch
~~~
这个模板用新目录results/ms3/reproduction，不覆盖旧产物。
MS4应复用调度方式，但使用自己的defense task manifest与runner。

experiments/ms3_verify_release.py是FASRC原产物的可选完整性检查工具；
它需要未入Git的manifest和逐次结果，MS4开发不需要执行它。
