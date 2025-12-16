from tool.processing import *
from tool.KNN import *

import pandas as pd
import numpy as np

df = pd.read_excel("./data/dataset.xlsx")

# 汇率转换
convert_usd_to_rmb(df)

# 颜色映射
mapper = ColorStyleMapper("./data/color.xlsx", "./data/style.xlsx")
df = mapper.transform(df)

preprocessor = SupplyChainPreprocessor()

# 数据清洗
df = preprocessor.clean(df)

# 事件标记
df = mark_events(df)

df[["是否准时", "延迟交货", "旺季缺货", "交期风险", "事件类型"]].head()

# 困难度打分
diff = DifficultyCompletion()
df = diff.complete_difficulty(df)

# knn缺失值填充
knn_filler = KNNImputer(n_neighbors=5, plot=False, verbose=True)
df = knn_filler.impute_missing_dates(df)

df.to_excel("./data/output.xlsx", index=False)


# =====================================================================

