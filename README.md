# SRAM DC 初始化项目结构

```text
SRAM/
├── ecgr/                      # ECGR 模型
│   ├── __init__.py            # ECGR 公共接口
│   ├── config.json            # 模型配置
│   ├── model.py               # 无参考和有参考预测入口
│   ├── core.py                # 电气条件编码与三种场景的参考修正
│   ├── electrical.py          # 器件参数、开关特征与电压松弛
│   ├── readout.py             # 电压读出与配对损失
│   ├── losses.py              # 两种读出模型的训练目标
│   ├── projection.py          # 基于电气响应的电压校准
│   ├── reference.py           # 跨尺寸与版图场景的参考校正
│   └── anchor_guards.py       # 版图与跨工作条件场景的锚点校正
├── radc/                      # RADC 模型
│   ├── __init__.py            # RADC 公共接口
│   ├── config.json            # 模型与训练配置
│   ├── model.py               # 编码器预训练与参考迁移入口
│   ├── experts.py             # 跨尺寸、版图和跨工作条件专家
│   ├── matching.py            # 版图节点对齐与候选选择
│   ├── transport.py           # 版图与跨工作条件的参考信息传递
│   └── losses.py              # 专家模型的训练损失
├── common/                    # 两种模型共用的模块
│   ├── __init__.py            # 包初始化
│   ├── graph.py               # 电路图与预测结果的张量定义
│   ├── encoder.py             # 层次图编码器
│   ├── decoder.py             # 连续电压解码器
│   ├── conductance.py         # 电源轨可达性与导电路径估计
│   ├── candidates.py          # 节点对齐与候选索引的数据结构
│   ├── matching.py            # 参考电路选择与节点匹配
│   ├── tcad_candidates.py     # 跨尺寸候选节点筛选
│   ├── p1_cross_graph.py      # 跨尺寸参考信息传递
│   └── sparse_attention.py    # 稀疏注意力计算
├── baselines/                 # 非学习对照方法
│   └── __init__.py            # Rail-based、Conducting-path-only、Restricted oracle
├── smoke_test.py              # 合成电路运行检查
├── requirements.txt           # Python 依赖
├── .gitignore                 # Git 文件忽略规则
└── README.md                  # 项目结构说明
```
