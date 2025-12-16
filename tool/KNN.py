# -*- coding: utf-8 -*-
import os
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

class KNNImputer:
    def __init__(self, n_neighbors=5, plot=True, verbose=True):
        self.n_neighbors = n_neighbors
        self.plot = plot
        self.verbose = verbose

    # ---------------------------
    # 主入口
    # ---------------------------
    def impute_missing_dates(self, df):
        if self.verbose:
            print("\n=== KNN 日期插补开始 ===")

        df = df.copy()

        # 构建特征
        df = self._prepare_features(df)

        # 分别处理两个目标字段
        df = self._run_knn_for_date(df, target="进仓日期", delta="delta_days")
        df = self._run_knn_for_date(df, target="查货日期", delta="查货_delta",
                                    extra_cond=(df["跟单QC"].notna()))

        # 删除临时列
        temp_cols = [c for c in df.columns if c.endswith("_delta") or c == "delta_days"]
        df.drop(columns=temp_cols, inplace=True, errors="ignore")

        if self.verbose:
            print("=== KNN 日期插补完成 ===")

        return df

    # --------------------------------
    # 构造全局特征（delta + 数值特征）
    # --------------------------------
    def _prepare_features(self, df):
        # 日期差分特征
        df["delta_days"] = (df["进仓日期"] - df["开船日期"]).dt.days
        df["查货_delta"] = (df["查货日期"] - df["开船日期"]).dt.days

        for col in ["销售交期", "采购交期", "建立日期"]:
            df[f"{col}_delta"] = (df[col] - df["开船日期"]).dt.days

        # 数值特征标准化前确保无缺失
        num_cols = ["数量", "采购金额"]
        for col in num_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(df[col].median())

        delta_cols = [c for c in df.columns if c.endswith("_delta")]
        for col in delta_cols:
            df[col] = df[col].fillna(df[col].median())
            
        return df

    # --------------------------------
    # 通用 KNN 插补器
    # --------------------------------
    def _run_knn_for_date(self, df, target, delta, extra_cond=None):
        """
        参数:
            target: 需要填补的日期列名
            delta: 目标列对应的差分名称，如 delta_days / 查货_delta
            extra_cond: 附加条件，如查货必须“跟单QC 不为空”
        """
        if extra_cond is None:
            missing_mask = df[target].isna()
        else:
            missing_mask = df[target].isna() & extra_cond

        if missing_mask.sum() == 0:
            if self.verbose:
                print(f"🔹 {target} 没有缺失值，跳过。")
            return df

        if self.verbose:
            print(f"\n▶ 开始插补：{target}（缺失 {missing_mask.sum()} 条）")

        # 可训练样本
        train = df.dropna(subset=[delta])
        X_cols = [c for c in df.columns if c.endswith("_delta")] + ["数量", "采购金额"]

        X_train = train[X_cols]
        y_train = train[delta].clip(upper=0)  # 延迟值都 ≤0
        X_missing = df.loc[missing_mask, X_cols]

        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_missing_s = scaler.transform(X_missing)

        # KNN
        knn = KNeighborsRegressor(n_neighbors=self.n_neighbors)
        knn.fit(X_train_s, y_train)
        y_pred = np.clip(knn.predict(X_missing_s), a_min=None, a_max=0)

        # 写回
        df.loc[missing_mask, delta] = y_pred
        df.loc[missing_mask, target] = df.loc[missing_mask, "开船日期"] + pd.to_timedelta(y_pred, unit="D")

        if self.verbose:
            print(f"✔ {target} 填补完成：{missing_mask.sum()} 条")

        # 可视化预测效果
        if self.plot:
            self._plot_predictions(y_train, knn.predict(X_train_s), title=target)

        return df

    # --------------------------------
    # 预测效果可视化
    # --------------------------------
    def _plot_predictions(self, y_true, y_pred, title):
        plt.figure(figsize=(6, 5))
        sns.scatterplot(x=y_true, y=y_pred, alpha=0.7)

        plt.xlabel("真实延迟天数")
        plt.ylabel("预测延迟天数")
        plt.title(f"KNN 预测效果：{title}")

        min_val = min(y_true.min(), y_pred.min())
        plt.plot([min_val, 0], [min_val, 0], "r--")

        plt.grid(alpha=0.4)
        plt.tight_layout()
        plt.show()