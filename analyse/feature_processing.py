# 需要的库
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from xgboost import XGBRegressor

from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor



from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score, classification_report, confusion_matrix
import shap

# ---------- 1. 基本清洗与日期转换 ----------
def parse_dates(df):
    date_cols = ['销售交期','采购交期','建立日期','进仓日期','开船日期','产前样批复时间','实际交付日期','查货日期']
    for c in date_cols:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors='coerce')
    return df

df = pd.read_excel("./data/output.xlsx")
df = parse_dates(df)

# ---------- 2. 构造时间特征 ----------
def add_time_features(df):
    # 示例：planned lead time, actual lead time, ship_to_warehouse_days
    if '采购交期' in df and '建立日期' in df:
        df['planned_lead_days'] = (df['采购交期'] - df['建立日期']).dt.days
    if '实际交付日期' in df and '建立日期' in df:
        df['actual_lead_days'] = (df['实际交付日期'] - df['建立日期']).dt.days
    # 交付时差已存在列 '交付时差'，否则计算
    if '交付时差' not in df.columns and '实际交付日期' in df and '采购交期' in df:
        df['交付时差'] = (df['实际交付日期'] - df['采购交期']).dt.days
    if '开船日期' in df and '进仓日期' in df:
        df['ship_to_wh_days'] = (df['进仓日期'] - df['开船日期']).dt.days
    # 是否查货/是否有QC（布尔）
    df['has_check_date'] = df['查货日期'].notna().astype(int) if '查货日期' in df.columns else 0
    df['has_qc'] = df['跟单QC'].notna().astype(int) if '跟单QC' in df.columns else 0
    # 月份/weekday
    if '建立日期' in df:
        df['order_month'] = df['建立日期'].dt.month
        df['order_weekday'] = df['建立日期'].dt.weekday
    return df

df = add_time_features(df)

# ---------- 3. 供应商级别历史指标（聚合特征） ----------
def supplier_aggregate_features(df):
    grp = df.groupby('供应商').agg(
        supplier_orders = ('订单号','nunique'),
        supplier_on_time_rate = ('是否准时', lambda x: np.mean(x==1) if x.notna().any() else np.nan),
        supplier_avg_delay = ('交付时差', lambda x: np.nanmean(x)),
        supplier_missing_rate = ('缺货', lambda x: np.mean(x==1) if '缺货' in df.columns else np.nan)
    ).reset_index()
    # 将聚合特征合并回主表
    df = df.merge(grp, on='供应商', how='left')
    return df

df = supplier_aggregate_features(df)


# ---------- 4. 选择特征与预处理 ----------
df['交付时差'] = (df['开船日期'] - df['销售交期']).dt.days
target = '交付时差'  # 假定为 0/1 或 True/False
# 数值特征
num_features = ['数量','采购金额','planned_lead_days','actual_lead_days','ship_to_wh_days',
                'supplier_orders','supplier_avg_delay', '年份', '月份']
num_features = [c for c in num_features if c in df.columns]
# 类别特征（低基数）
cat_features = ['品牌','业务小组','运输方式','生产类型','供应商','业务员','款式','旺季']
cat_features = [c for c in cat_features if c in df.columns]

# 简单 train/test 划分（分层）
df_model = df.copy().dropna(subset=[target])  # 目标缺失行剔除
X = df_model[num_features + cat_features]
y = (df_model[target].astype(int) if df_model[target].dtype != 'int' else df_model[target])

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)

# 构造 ColumnTransformer
num_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler())
])
cat_pipeline = Pipeline([
    ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse=False))
])
preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_features),
    ('cat', cat_pipeline, cat_features)
])

models = {
    "RandomForest": RandomForestRegressor(
        n_estimators=300, max_depth=None, random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    ),
    "LightGBM": LGBMRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=-1,
        subsample=0.8, colsample_bytree=0.8, random_state=42
    )
}

# ---------------------------
# 3. 定义指标（回归）
# ---------------------------
scoring = {
    "RMSE": make_scorer(lambda y, y_pred: mean_squared_error(y, y_pred, squared=False)),
    "MAE": make_scorer(mean_absolute_error),
    "R2": make_scorer(r2_score)
}

# ---------------------------
# 4. 5折交叉验证
# ---------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
results = []

for model_name, model in models.items():

    pipe = Pipeline([
        ('pre', preprocessor),
        ('clf', model)
    ])

    cv_result = cross_validate(
        pipe, X_train, y_train,
        cv=kf,
        scoring=scoring,
        return_train_score=False,
        n_jobs=-1
    )

    results.append({
        "Model": model_name,
        "RMSE_mean": cv_result["test_RMSE"].mean(),
        "RMSE_std": cv_result["test_RMSE"].std(),
        "MAE_mean": cv_result["test_MAE"].mean(),
        "MAE_std": cv_result["test_MAE"].std(),
        "R2_mean": cv_result["test_R2"].mean(),
        "R2_std": cv_result["test_R2"].std()
    })

# ---------------------------
# 5. 保存 CSV
# ---------------------------
result_df = pd.DataFrame(results)
result_df.to_csv("model_cv_comparison.csv", index=False)

print("模型对比结果已保存为 model_cv_comparison.csv")
print(result_df)
