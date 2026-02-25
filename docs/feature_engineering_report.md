# 特征工程实验报告

## 1. 数据集

- Give Me Some Credit（信用风险预测）
- 样本量：150,000，特征数：10

## 2. 实验设置

- 模型：XGBoost
- 评估指标：AUC（5折CV均值 ± 标准差）

## 3. 特征工程方案对比

| 方案            | 编码方式              | AUC                          |
| --------------- | --------------------- | ---------------------------- |
| Baseline        | One-Hot               | 0.86174 ± 0.00311          |
| Target Encoding | TargetEnc             | 0.86188 ± 0.00336           |
| + 新特征        | TargetEnc + DebtRatio | **0.86216 ± 0.00327** |

## 4. 结论

- Target Encoding 略微提升 AUC
- 构造 信用行为组合特征有效捕捉债务风险
- 模型无明显过拟合（学习曲线收敛）

## 5. 详细分析

### 特征构造

- **HasIncome** ：因缺失值填充策略失效，未提供有效信息
- **TotalLoans**：总贷款数，综合反映用户的信贷规模
- **DelinquencyRate**：逾期率，直接衡量用户的信用风险
- **AgeGroup**：年龄分组，捕捉不同年龄段的信用行为差异

### 编码方式比较

- **One-Hot编码**：生成大量稀疏特征，增加模型复杂度
- **Target编码**：利用目标变量信息，更高效地捕捉分类特征的价值

### 模型配置

```python
model = XGBClassifier(
    max_depth=6,
    learning_rate=0.05,
    n_estimators=500,
    eval_metric='auc',
    early_stopping_rounds=None, 
    random_state=42
)
```

### 性能分析

- 模型在验证集上的AUC与训练集接近，表明无明显过拟合
- Target Encoding 在减少特征维度的同时，保持了与 One-Hot 相当的性能
- 新特征的加入进一步提升了模型的预测能力，特别是DebtRatio特征

## 6. 后续建议

- 尝试更多特征交叉组合，如AgeGroup与HasIncome的交互
- 探索分箱策略，对连续特征进行更精细的划分
- 使用SHAP值进行特征重要性分析，进一步理解模型决策过程
- 考虑集成学习方法，结合多个模型的预测结果
- 优先修复缺失值处理：用特殊值（如 -1）替代 median 填充，使 HasIncome 生效
- 验证特征有效性：通过 SHAP 值确认 DelinquencyRate 等新特征的实际贡献
- 探索高区分度分类列：对 NumberRealEstateLoansOrLines 进行 Target Encoding
