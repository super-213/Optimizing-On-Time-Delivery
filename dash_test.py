import dash
from dash import dcc, html, Input, Output
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib
import numpy as np

# ----------------------------
# 数据准备
# ----------------------------
df = pd.read_excel("/Volumes/HIKSEMI/作业/23级创新教育实践大作业选题/3/data/output.xlsx")
df['月份'] = pd.to_numeric(df['月份'], errors='coerce').fillna(0).astype(int)
df['month_sin'] = np.sin(2 * np.pi * (df['月份'] - 1) / 12)
df['month_cos'] = np.cos(2 * np.pi * (df['月份'] - 1) / 12)

df2 = pd.read_csv("/Volumes/HIKSEMI/作业/23级创新教育实践大作业选题/3/supplier_scores_with_tier.csv")
xgb_clf = joblib.load("/Volumes/HIKSEMI/作业/23级创新教育实践大作业选题/3/xgb.pkl")
suppliers = df["供应商"].unique()

use_cols = [
    '品牌','业务小组','业务员','颜色','数量','采购金额',
    '销售交期','采购交期','出运数量','难度系数','款式','类型','运输方式','生产类型',
    '供应商','跟单QC','跟单备注','产前样批复时间','年份','底色',
    '类型1','类型2','备注','款式_分类','月份','旺季','缺货', 
    'month_sin','month_cos'
]

# 雷达图指标列
radar_cols = ['D_on_time', 'D_delay', 'S_var', 'Q', 'R']

# 归一化雷达图指标
scaler = MinMaxScaler()
radar_vals = scaler.fit_transform(df2[radar_cols].fillna(0))
radar_norm_df = pd.DataFrame(radar_vals, columns=radar_cols)
radar_norm_df['供应商'] = df2['供应商'].values
radar_norm_df['score'] = df2['score'].values

# --------------------------
# Dash App
# --------------------------
app = dash.Dash(__name__)
app.title = "供应商可视化面板"

# 布局 Layout
app.layout = html.Div([
    dcc.Tabs([
        # ===== Tab 1：概览 =====
        dcc.Tab(label="概览 Overview", children=[
            html.H2("所有供应商整体情况"),

            # —————— 第1行：仪表盘 + 平均延误天数 ——————
            html.Div([
                html.Div([
                    html.H4("平均交准率"),
                    dcc.Graph(id="avg_accuracy_gauge", style={"height": "350px"})
                ], style={
                    "width": "48%",
                    "display": "inline-block",
                    "verticalAlign": "top"
                }),

                html.Div([
                    html.H4("平均延误天数"),
                    html.Div(id="avg_delay", style={"fontSize": "28px", "marginTop": "60px"})
                ], style={
                    "width": "45%",
                    "display": "inline-block",
                    "verticalAlign": "top",
                    "marginLeft": "5%"
                }),
            ], style={"marginBottom": "30px"}),  # 行间距

            # —————— 第2行：Score 分布图——————
            html.Div([
                html.Div([
                    html.H4("整体可靠性分布"),
                    dcc.Graph(id="score_violin_chart", style={"height": "350px"})
                ], style={
                    "width": "48%",
                    "display": "inline-block",
                    "verticalAlign": "top"
                }),

                html.Div([
                    html.H4("分组可靠性分布"),
                    dcc.Graph(id="score_box_by_tier_chart", style={"height": "350px"})
                ], style={
                    "width": "48%",
                    "display": "inline-block",
                    "verticalAlign": "top",
                    "marginLeft": "2%"
                }),
            ], style={"marginBottom": "30px"}),

            # —————— 第3行：延误时间分布 + 供应商排行榜 ——————
            html.Div([
                html.Div([
                    html.H3("延误时间分布"),
                    dcc.Graph(id="delay_dist_chart", style={"height": "400px"})
                ], style={
                    "width": "48%",
                    "display": "inline-block",
                    "verticalAlign": "top"
                }),

                html.Div([
                    html.H3("供应商可靠性排行榜"),
                    dcc.Graph(id="ranking_chart", style={"height": "400px"})
                ], style={
                    "width": "48%",
                    "display": "inline-block",
                    "verticalAlign": "top",
                    "marginLeft": "2%"
                }),
            ], style={"marginBottom": "30px"}),

            # —————— 剩余图表 ——————
            html.H3("供应商 × 款式延误率热力图"),
            dcc.Graph(id="delay_heatmap", style={"height": "450px"}),

            html.H3("历史延迟原因时间线"),
            dcc.Graph(id="global_delay_reason_timeline", style={"height": "300px"}),
        ]),

        # ===== Tab 2：供应商详情 =====
        dcc.Tab(label="供应商详情 Supplier Detail", children=[
            html.H2("供应商分析"),
            dcc.Dropdown(
                id="supplier_select",
                options=[{"label": s, "value": s} for s in suppliers],
                value=suppliers[0],
                style={"width": "40%"}
            ),

            # —————— 供应商延误概率 ——————
            html.Div(
                id="supplier_delay_prob",
                style={"fontSize": 20, "color": "red", "marginTop": "15px", "fontWeight": "bold"}
            ),

            # —————— 雷达图 + 箱线图 + 分布图 ——————
            html.Div([
                html.Div([
                    html.H3("供应商特点"),
                    dcc.Graph(id="radar_chart", style={"height": "350px"})
                ], style={
                    "width": "32%",
                    "display": "inline-block",
                    "verticalAlign": "top"
                }),

                html.Div([
                    html.H3("延误时间箱线图"),
                    dcc.Graph(id="box_chart", style={"height": "350px"})
                ], style={
                    "width": "32%",
                    "display": "inline-block",
                    "verticalAlign": "top",
                    "marginLeft": "2%"
                }),

                html.Div([
                    html.H3("延误时间分布图"),
                    dcc.Graph(id="supplier_delay_dist_chart", style={"height": "350px"})
                ], style={
                    "width": "32%",
                    "display": "inline-block",
                    "verticalAlign": "top",
                    "marginLeft": "2%"
                }),
            ], style={"marginTop": "20px", "marginBottom": "30px"}),

            # —————— 延迟原因时间线——————
            html.H3("历史延迟原因 (按交付日期)"),
            dcc.Graph(id="delay_reason_timeline", style={"height": "300px"}),
        ]),
    ])
])

# ==========================
# Tab 1 Callback：概览
# ==========================
@app.callback(
    Output("avg_accuracy_gauge", "figure"),
    Output("avg_delay", "children"),
    Output("score_violin_chart", "figure"),
    Output("score_box_by_tier_chart", "figure"),
    Output("ranking_chart", "figure"),
    Output("delay_dist_chart", "figure"),
    Output("delay_heatmap", "figure"),
    Output("global_delay_reason_timeline", "figure"), 
    Input("avg_accuracy_gauge", "id")  # dummy trigger
)
def update_overview(_):
    avg_acc = df["是否准时"].mean() * 100
    avg_delay = df["交付时差"].mean()
    # 仪表盘图
    gauge_fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=avg_acc,
        title={'text': "平均交准率 (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#71c9ce"},
            'steps': [
                {'range': [0, 60], 'color': '#e3fdfd'},
                {'range': [60, 80], 'color': '#a6e3e9'},
                {'range': [80, 100], 'color': '#71c9ce'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': avg_acc
            }
        }
    ))
        # —————— Score 小提琴图 ——————
    violin_fig = px.violin(
        df2,
        x='score',
        box=True,
        points='outliers',
        title='整体可靠性分布',
        labels={'score': 'Score'}
    )
    violin_fig.update_layout(yaxis_title='Score', title_x=0.5)

    # —————— 按 Tier 分组箱线图 ——————
    box_fig = px.box(
        df2,
        y='tier',
        x='score',
        title='分组可靠性分布',
        labels={'tier': 'Tier', 'score': 'Score'},
        points='suspectedoutliers'
    )
    box_fig.update_layout(xaxis_title='Tier', yaxis_title='Score', title_x=0.5)
    
    # 排行榜
    ranking = df2.sort_values(by='score', ascending=True)
    fig_rank = px.bar(
        ranking,
        x='score',
        y='供应商',
        orientation='h',
        title='Supplier Score Ranking',
        labels={'score': 'Score', '供应商': 'Supplier'},
    )

    # 延误分布
    fig_delay_dist = px.histogram(df, x="交付时差", nbins=45, title="延误时间分布")

    # 延误率热力图
    df["delay"] = 1 - df["是否准时"]
    delay_rate = df.groupby(["供应商", "款式"])["delay"].mean().reset_index()
    fig_heatmap = px.imshow(
        delay_rate.pivot(index="供应商", columns="款式", values="delay"),
        color_continuous_scale="Reds",
        labels=dict(x="款式", y="供应商", color="延误率"),
        aspect="auto"
    )
    fig_heatmap.update_layout(
        title="不同供应商——款式的延误率",
        xaxis_title="款式",
        yaxis_title="供应商"
    )

    # —————— 全局延迟原因时间线 ——————
    # 筛选有延迟原因的记录
    df_delayed = df[df["延迟原因"].notna() & (df["延迟原因"] != "")].copy()
    df_delayed["实际交付日期"] = pd.to_datetime(df_delayed["实际交付日期"])

    if len(df_delayed) == 0:
        timeline_fig = go.Figure()
        timeline_fig.add_annotation(
            text="暂无延迟原因记录",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False, font_size=20
        )
        timeline_fig.update_layout(
            title="历史延迟原因时间线",
            xaxis_visible=False, yaxis_visible=False,
            height=300
        )
    else:
        # 轻微抖动 y 避免重叠（可选，更清晰）
        np.random.seed(42)
        df_delayed["y_jitter"] = 1 + np.random.uniform(-0.05, 0.05, size=len(df_delayed))

        timeline_fig = px.scatter(
            df_delayed,
            x="实际交付日期",
            y="y_jitter",
            color="延迟原因",
            hover_data=["供应商", "订单号", "交付时差", "款式"],  # 按需增删
            title="历史延迟原因时间线（所有供应商）",
            labels={"实际交付日期": "实际交付日期", "延迟原因": "延迟原因"},
            height=300
        )
        timeline_fig.update_yaxes(visible=False, showticklabels=False)
        timeline_fig.update_layout(
            title_x=0.5,
            legend_title_text="延迟原因",
            margin=dict(t=50, b=50)
        )

    return (
        gauge_fig,
        f"{avg_delay:.2f} 天",
        violin_fig,
        box_fig,
        fig_rank,
        fig_delay_dist,
        fig_heatmap,
        timeline_fig
    )

# ==========================
# Tab 2 Callback：供应商详情
# ==========================
def get_radar_figure(values, labels, title):
    values_closed = list(values) + [values[0]]
    labels_closed = list(labels) + [labels[0]]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values_closed,
        theta=labels_closed,
        fill='toself',
        name=title,
        line=dict(width=3)
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(range=[0, 1], visible=True)
        ),
        showlegend=False,
        title=title
    )
    return fig

@app.callback(
    Output("radar_chart", "figure"),
    Output("box_chart", "figure"),
    Output("supplier_delay_dist_chart", "figure"),
    Output("supplier_delay_prob", "children"),
    Output("delay_reason_timeline", "figure"),
    Input("supplier_select", "value")
)
def update_supplier(supplier_name):
    # 过滤供应商数据
    d = df[df["供应商"] == supplier_name]
    sample = d.iloc[[-1]][use_cols].copy()

    # 处理日期字段
    for col in ['销售交期', '采购交期', '产前样批复时间']:
        sample[col] = pd.to_datetime(sample[col]).astype(int) // 10**9

    try:
        proba = xgb_clf.predict_proba(sample)[0]
        delay_prob = proba[1]  # 假设 1 = 延误
        prob_text = f"预测延误概率: {delay_prob:.2%}"
    except Exception as e:
        prob_text = f"预测出错: {str(e)}"

    # 雷达图
    row = radar_norm_df[radar_norm_df["供应商"] == supplier_name].iloc[0]
    vals = row[radar_cols].values
    radar_fig = get_radar_figure(vals, radar_cols, f"{supplier_name} 雷达图")

    # 箱线图
    box_fig = px.box(d, x="交付时差", title=f"{supplier_name} 延误时间箱线图")

    # 延误分布
    dist_fig = px.histogram(d, x="交付时差", nbins=15, title=f"{supplier_name} 延误分布")

    # —————— 延迟原因时间线图 ——————
    # 筛选有「延迟原因」的记录
    d_delayed = d[d["延迟原因"].notna() & (d["延迟原因"] != "")].copy()
    
    d_delayed["实际交付日期"] = pd.to_datetime(d_delayed["实际交付日期"])
    
    if len(d_delayed) == 0:
        timeline_fig = go.Figure()
        timeline_fig.add_annotation(
            text="无延迟记录",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False, font_size=20
        )
        timeline_fig.update_layout(
            title="历史延迟原因",
            xaxis_visible=False, yaxis_visible=False
        )
    else:
        # 轻微抖动 y 值避免点重叠
        np.random.seed(42)
        d_delayed["y_jitter"] = 1 + np.random.uniform(-0.05, 0.05, size=len(d_delayed))

        timeline_fig = px.scatter(
            d_delayed,
            x="实际交付日期",
            y="y_jitter",
            color="延迟原因",
            hover_data=["订单号", "交付时差", "款式"],
            title=f"{supplier_name}：历史延迟原因时间线",
            labels={"实际交付日期": "实际交付日期", "延迟原因": "延迟原因"},
            height=300
        )
        timeline_fig.update_yaxes(visible=False, showticklabels=False)
        timeline_fig.update_layout(
            title_x=0.5,
            legend_title_text="延迟原因",
            margin=dict(t=50, b=50)
        )
    return radar_fig, box_fig, dist_fig, prob_text, timeline_fig

# ==========================
# 启动 Dash
# ==========================
if __name__ == "__main__":
    app.run(debug=True)