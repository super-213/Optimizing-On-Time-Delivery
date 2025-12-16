import pandas as pd
import logging
from tqdm import tqdm
from dateutil import parser

def convert_usd_to_rmb(df):
    """
    将 DataFrame 中 '采购币别' 为 'USD' 的 '采购金额' 按年份转换为 RMB
    - 原地修改 '采购币别' 为 'RMB'
    - 原地修改 '采购金额' 为换算后的 RMB 金额
    - 支持大小写（如 'usd', 'USD', 'Usd'）
    
    返回：无（原地修改 df）
    """
    # 定义年份-汇率映射
    exchange_rate = {
        2020: 6.897,
        2021: 6.451,
        2022: 6.726,
        2023: 7.047,
        2024: 7.200
    }

    # 确保 '年份' 是整数类型
    if not pd.api.types.is_integer_dtype(df['年份']):
        df['年份'] = pd.to_numeric(df['年份'], errors='coerce').astype('Int64')

    # 标准化币别列（转大写 + 去空格）
    df['采购币别'] = df['采购币别'].str.strip().str.upper()

    # 找出 USD 行
    usd_mask = df['采购币别'] == 'USD'

    # 检查是否有未定义年份
    unknown_years = df.loc[usd_mask, '年份'].dropna().unique()
    unknown_years = [y for y in unknown_years if y not in exchange_rate]
    if unknown_years:
        print(f"警告：以下年份无汇率定义，请补充：{unknown_years}")

    # 映射汇率 缺失年份用最近一年替代
    df.loc[usd_mask, '汇率'] = df.loc[usd_mask, '年份'].map(exchange_rate)

    # 汇率缺失处理：用前向填充或默认 7.0
    if df['汇率'].isna().any():
        df['汇率'] = df['汇率'].fillna(method='ffill').fillna(7.0)

    # 执行转换：采购金额 * 汇率
    df.loc[usd_mask, '采购金额'] = df.loc[usd_mask, '采购金额'] * df.loc[usd_mask, '汇率']

    # 更新币别为 RMB
    df.loc[usd_mask, '采购币别'] = 'RMB'

    # 删除临时列
    df.drop(columns=['汇率'], inplace=True, errors='ignore')

    print(f"已转换 {usd_mask.sum()} 行 USD 金额为 RMB")

# 日志系统配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


class ColorStyleMapper:
    """颜色与款式映射工具类"""

    REQUIRED_COLOR_COLUMNS = ['颜色', '底色', '配色1', '配色2', '类型1', '类型2', '备注']
    REQUIRED_STYLE_COLUMNS = ['款式', '分类']

    def __init__(self, color_info_path, style_info_path, sheet_name=0):
        logger.info("读取中...")

        self.color_info = pd.read_excel(color_info_path, sheet_name=sheet_name)
        self.style_info = pd.read_excel(style_info_path, sheet_name=sheet_name)

        self._validate_columns()
        self._prepare_mappings()

        logger.info("加载完毕")

    # =====================================================
    # 数据检查
    # =====================================================
    def _validate_columns(self):
        """确保 Excel 里有必要的字段"""
        missing_color = set(self.REQUIRED_COLOR_COLUMNS) - set(self.color_info.columns)
        missing_style = set(self.REQUIRED_STYLE_COLUMNS) - set(self.style_info.columns)

        if missing_color:
            raise ValueError(f"颜色信息缺少字段: {missing_color}")
        if missing_style:
            raise ValueError(f"款式信息缺少字段: {missing_style}")

    # 映射准备
    def _prepare_mappings(self):
        """将颜色和款式信息转换为字典 / DataFrame 用于快速映射"""

        # 颜色映射表
        self.color_map_df = self.color_info[self.REQUIRED_COLOR_COLUMNS].set_index("颜色")

        # 款式映射 dict
        self.style_map = self.style_info.set_index("款式")["分类"].to_dict()

    # 颜色标签映射（完全向量化）
    def map_color_labels(self, df, use_progress=False):
        """为 df 添加颜色标签"""
        logger.info("开始颜色标签映射...")

        if "颜色" not in df.columns:
            raise KeyError("输入 df 必须包含 '颜色' 列")

        # merge
        df_merged = df.merge(
            self.color_map_df,
            how="left",
            left_on="颜色",
            right_index=True
        )

        # 检查未匹配颜色
        missing_colors = df_merged["底色"].isna().sum()
        if missing_colors:
            logger.warning(f"有 {missing_colors} 行颜色未匹配，将置为 None")

        logger.info("颜色标签映射完成。")
        return df_merged

    # 款式归类
    def map_style_categories(self, df):
        """款式归类"""
        logger.info("开始款式归类...")

        if "款式" not in df.columns:
            raise KeyError("输入 df 必须包含 '款式' 列")

        # 映射
        df["款式_分类"] = df["款式"].map(self.style_map)

        # 统计未匹配的
        unmapped = df["款式_分类"].isna().sum()
        if unmapped > 0:
            logger.warning(f"{unmapped} 个款式未识别，自动设为 '其它'")
            df.loc[df["款式_分类"].isna(), "款式_分类"] = "其它"

        logger.info(f"款式归类完成，共 {df['款式_分类'].nunique()} 个分类。")
        return df

    # =====================================================
    # 综合处理
    # =====================================================
    def transform(self, df):
        """同时进行颜色标签 + 款式分类"""
        logger.info("开始处理 df ...")

        df = self.map_color_labels(df)
        df = self.map_style_categories(df)

        logger.info("全部处理完成")
        return df

class SupplyChainPreprocessor:
    def __init__(self):
        # 可在此扩展参数，例如旺季月份、是否保存日志等
        self.date_cols = ["销售交期", "采购交期", "进仓日期", "开船日期",
                          "查货日期", "建立日期", "产前样批复时间"]
        self.drop_cols = ["Unnamed: 0", "查货图片", "销售合同"]

    def parse_date(self, x):
        """统一日期解析"""
        try:
            return parser.parse(str(x), yearfirst=True, dayfirst=False)
        except:
            return pd.NaT

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()

        # ============= 1. 删除无用列 =============
        df = df.drop(columns=[c for c in self.drop_cols if c in df.columns], errors="ignore")

        # ============= 2. 去重 =============
        df = df.drop_duplicates()

        # ============= 3. 去掉字符串前后空格 =============
        df = df.apply(lambda col: col.str.strip() if col.dtype == "object" else col)

        # ============= 4. 日期解析 =============
        for col in self.date_cols:
            if col in df.columns:
                df[col] = df[col].apply(self.parse_date)

        # ============= 5. 逻辑异常剔除 =============
        # 进仓日期不能大于开船日期
        if set(["进仓日期", "开船日期"]).issubset(df.columns):
            mask = df["进仓日期"] > df["开船日期"]
            df = df[~mask]

        # 查货日期不能大于开船日期
        if set(["查货日期", "开船日期"]).issubset(df.columns):
            mask = df["查货日期"] > df["开船日期"]
            df = df[~mask]

        # ============= 6. 异常值处理 =============
        if "数量" in df.columns:
            df.loc[df["数量"] < 0, "数量"] = None

        # 出运数量不能大于采购数量
        if set(["出运数量", "数量"]).issubset(df.columns):
            mask = df["出运数量"] > df["数量"]
            df.loc[mask, "出运数量"] = None

        # ============= 7. IQR 异常值检测（超额比例） =============
        if set(["数量", "出运数量"]).issubset(df.columns):
            tmp = df.dropna(subset=["数量", "出运数量"]).copy()
            tmp["超额比例"] = (tmp["出运数量"] - tmp["数量"]) / tmp["数量"]

            Q1 = tmp["超额比例"].quantile(0.25)
            Q3 = tmp["超额比例"].quantile(0.75)
            IQR = Q3 - Q1

            low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

            mask = (tmp["超额比例"] >= low) & (tmp["超额比例"] <= high)
            clean_ids = tmp[mask].index

            removed = len(tmp) - len(clean_ids)

            print("\n[IQR 异常值检测结果]")
            print(f"共检测记录数：{len(tmp)}")
            print(f"剔除异常值：{removed} 条，占比 {removed / len(tmp) * 100:.2f}%")

            df = df.loc[clean_ids]

        # ============= 8. 实际交付日期 =============
        df["实际交付日期"] = df["进仓日期"].fillna(df["开船日期"])

        # ============= 9. 交付时差 =============
        df["交付时差"] = (df["实际交付日期"] - df["销售交期"]).dt.days

        # ============= 10. 是否准时 =============
        df["是否准时"] = (df["交付时差"] <= 0).astype(int)

        # ============= 11. 旺季标注 =============
        df["月份"] = df["实际交付日期"].dt.month
        df["旺季"] = df["月份"].isin([3, 4, 5, 9, 10, 11]).astype(int)

        print("数据清洗完成（含 IQR 异常检测 + 日期逻辑校验）")

        return df

def mark_events(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ============= 1. 延迟交货（Late Delivery） =============
    df["延迟交货"] = (df["交付时差"] > 0).astype(int)

    # 未交付也算延迟
    if "实际交付日期" in df.columns and "采购交期" in df.columns:
        df.loc[df["实际交付日期"].isna() & df["采购交期"].notna(), "延迟交货"] = 1

    # ============= 2. 旺季缺货（Peak Shortage） =============
    peak_months = [3, 4, 5, 9, 10, 11]
    df["旺季"] = df["实际交付日期"].dt.month.isin(peak_months).astype(int)

    # 缺货
    if set(["出运数量", "数量"]).issubset(df.columns):
        df["缺货"] = (df["出运数量"].fillna(0) < df["数量"].fillna(0)).astype(int)
    else:
        df["缺货"] = 0

    df["旺季缺货"] = ((df["旺季"] == 1) & (df["缺货"] == 1)).astype(int)

    # ============= 3. 交期风险（提前不足3天） =============
    if "交付时差" in df.columns:
        df["交期风险"] = ((df["交付时差"] > -3) & (df["交付时差"] <= 0)).astype(int)
    else:
        df["交期风险"] = 0

    # ============= 4. 延迟原因（新增） =============
    df["延迟原因"] = None

    # 4.1 缺货导致延迟
    df.loc[(df["延迟交货"] == 1) & (df["缺货"] == 1), "延迟原因"] = "缺货导致延迟"

    # 4.2 质量问题导致延迟（示例逻辑：查货日期 > 采购交期 + buffer）
    if "查货日期" in df.columns:
        df.loc[
            (df["延迟交货"] == 1) &
            (df["查货日期"] > df["采购交期"]),
            "延迟原因"
        ] = "质量问题导致延迟"

    # 4.3 样品批复导致延迟（示例逻辑：产前样批复时间晚于采购交期）
    if "产前样批复时间" in df.columns:
        df.loc[
            (df["延迟交货"] == 1) &
            (df["产前样批复时间"] > df["采购交期"]),
            "延迟原因"
        ] = "样品批复滞后导致延迟"

    # 4.4 如果原因还没被判定，则按时差进行延迟等级划分
    df.loc[(df["延迟交货"] == 1) & df["延迟原因"].isna(), "延迟原因"] = (
        df["交付时差"].apply(
            lambda x: "一级延迟" if 1 <= x <= 7 else
                      "二级延迟" if 8 <= x <= 14 else
                      "三级延迟"
        )
    )

    # ============= 5. 整体事件类型 =============
    df["事件类型"] = "正常"

    df.loc[df["延迟交货"] == 1, "事件类型"] = "延迟交货"
    df.loc[df["旺季缺货"] == 1, "事件类型"] = "旺季缺货"
    df.loc[df["交期风险"] == 1, "事件类型"] = "交期风险"

    # 将延迟原因补充到事件类型中（可选）
    df.loc[df["延迟交货"] == 1, "事件类型"] = df["延迟原因"]

    print("事件标记完成（含延迟原因）")

    return df

# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import re

class DifficultyCompletion:
    def __init__(self):
        self.KEY_HARD = [
            '返修', '返工', '客诉', '工厂承担', '色差', '修色', '尺寸不稳定', '偏大', '偏小',
            '担保出运', '抽纱', '接线不良', '起吊', '扭', '爆口', '掉坑', '脏污', '水印',
            '针路印', '印花有缺口', '粘连', '走前', '下摆不直', '未拷边', '线头', '环口'
        ]
        self.KEY_EASY = ['全部出运', '无异常', '合格', 'OK', '尾查已通过']
    
    def score_row(self, row: pd.Series) -> int:
        """为单行数据打分"""
        score = 0
        
        # 款式复杂度
        style = str(row.get('款式', ''))
        if re.search(r'连体|西装|外套|夹克|厚类', style):
            score += 25
        elif re.search(r'连衣裙|半身裙|裤装', style):
            score += 15
        elif re.search(r'衬衫|T桖|背心|吊带', style):
            score += 5

        # 生产类型
        if str(row.get('生产类型', '')) == '梭织':
            score += 15

        # 数量
        qty = pd.to_numeric(row.get('数量', 0), errors='coerce')
        if qty >= 1000:
            score += 15
        elif qty >= 500:
            score += 8

        # 验货结果
        chk = str(row.get('验货结果', ''))
        if '担保' in chk or '返修' in chk:
            score += 20
        elif '部分出运' in chk:
            score += 8

        # 备注关键词
        note = str(row.get('跟单备注', '')) + str(row.get('业务员备注', ''))
        note = note.lower()
        if any(k in note for k in self.KEY_HARD):
            score += 20
        if any(k in note for k in self.KEY_EASY):
            score -= 10

        # 颜色/印花
        color = str(row.get('颜色', ''))
        if re.search(r'印花|条纹|格子|多色|烫钻|绣花', color):
            score += 10

        return max(0, min(100, score))
    
    def score2level(self, x):
        """分数映射到等级"""
        if x >= 80:
            return 'E'
        elif x >= 60:
            return 'D'
        elif x >= 40:
            return 'C'
        elif x >= 20:
            return 'B'
        else:
            return 'A'
    
    def complete_difficulty(self, df):
        """补齐难度系数"""
        print("=== 难度系数补齐 ===")
        
        # 统一空值
        df['难度系数'] = df['难度系数'].astype(str).str.strip()
        df.loc[df['难度系数'].isin(['', 'nan', 'NaN', 'None']), '难度系数'] = np.nan
        
        # 补齐缺失值
        mask = df['难度系数'].isna()
        df.loc[mask, '难度系数'] = (
            df[mask].apply(self.score_row, axis=1).apply(self.score2level)
        )
        
        # 冲突检查
        conflict = df.groupby(['订单号', '颜色']).filter(lambda g: g['难度系数'].nunique() > 1)
        if not conflict.empty:
            print('发现同一订单+颜色存在多种难度系数，请人工复核：')
            print(conflict[['订单号', '颜色', '难度系数']].drop_duplicates())
        
        print(f"难度系数补齐完成！共补齐 {mask.sum()} 条缺失记录")
        print("难度系数分布：")
        print(df['难度系数'].value_counts().sort_index())
        
        return df