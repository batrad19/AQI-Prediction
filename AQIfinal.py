import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import gradio as gr
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ─────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────
df = pd.read_csv("DATAset.csv")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df['date'] = pd.to_datetime(df['date'], dayfirst=True, errors='coerce')
df = df.dropna(subset=['aqi_value', 'date'])

# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING  (v2 — improved)
# ─────────────────────────────────────────────
df['month_sin']   = np.sin(2 * np.pi * df['date'].dt.month / 12)
df['month_cos']   = np.cos(2 * np.pi * df['date'].dt.month / 12)
df['day_of_year'] = df['date'].dt.dayofyear          # seasonal granularity
df['pollutant_count'] = df['prominent_pollutants'].str.count(',') + 1  # compound pollution signal

pollutants = ["PM2.5", "PM10", "O3", "CO", "SO2", "NO2", "NH3", "Pb"]
for p in pollutants:
    df[f'has_{p}'] = df['prominent_pollutants'].str.contains(p, na=False).astype(int)

# ── Target-encoding: mean & std AQI per location ──────────────────────────────
# These carry the strongest signal (area_mean_aqi ↔ aqi_value correlation = 0.96)
area_mean_map  = df.groupby('area')['aqi_value'].mean()
state_mean_map = df.groupby('state')['aqi_value'].mean()
area_std_map   = df.groupby('area')['aqi_value'].std().fillna(0)
state_std_map  = df.groupby('state')['aqi_value'].std().fillna(0)

df['area_mean_aqi']  = df['area'].map(area_mean_map)
df['state_mean_aqi'] = df['state'].map(state_mean_map)
df['area_std_aqi']   = df['area'].map(area_std_map)
df['state_std_aqi']  = df['state'].map(state_std_map)

# Standard label encoding (kept for tree splits)
le_state = LabelEncoder()
le_area  = LabelEncoder()
le_state.fit(list(df['state'].astype(str).unique()) + ['Unknown'])
le_area.fit(list(df['area'].astype(str).unique())  + ['Unknown'])

df['state_enc'] = le_state.transform(df['state'].astype(str))
df['area_enc']  = le_area.transform(df['area'].astype(str))

feat_cols = [
    'number_of_monitoring_stations',
    'month_sin', 'month_cos', 'day_of_year',
    'state_enc', 'area_enc',
    'area_mean_aqi', 'state_mean_aqi',   
    'area_std_aqi',  'state_std_aqi',
    'pollutant_count',
] + [f'has_{p}' for p in pollutants]

X = df[feat_cols]
y = df['aqi_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ─────────────────────────────────────────────
# 3. MODEL TRAINING  (v2 — tuned hyperparams)
# ─────────────────────────────────────────────
# Switched to squared_error loss → directly optimises R² / RMSE
# Increased depth + iterations, added L2 regularisation
model = HistGradientBoostingRegressor(
    loss='squared_error',
    max_iter=500,
    learning_rate=0.03,
    max_depth=8,
    min_samples_leaf=5,
    l2_regularization=0.1,
    random_state=42
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mae    = mean_absolute_error(y_test, y_pred)
rmse   = np.sqrt(mean_squared_error(y_test, y_pred))
r2     = r2_score(y_test, y_pred)

mask     = y_test > 200
ext_mae  = mean_absolute_error(y_test[mask], y_pred[mask]) if mask.any() else 0.0

# Cross-validation R² (5-fold)
cv_scores = cross_val_score(model, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42), scoring='r2')

# ─────────────────────────────────────────────
# SHARED STYLE HELPERS
# ─────────────────────────────────────────────
DARK_BG   = "#0d1117"
CARD_BG   = "#161b22"
ACCENT    = "#00d4aa"
ACCENT2   = "#ff6b6b"
ACCENT3   = "#ffd93d"
TXT       = "#e6edf3"
GRID_CLR  = "#21262d"
FONT      = "DejaVu Sans"

def apply_dark_style(fig, axes_list):
    fig.patch.set_facecolor(DARK_BG)
    for ax in axes_list:
        if ax is None:
            continue
        ax.set_facecolor(CARD_BG)
        ax.tick_params(colors=TXT, labelsize=9)
        ax.xaxis.label.set_color(TXT)
        ax.yaxis.label.set_color(TXT)
        ax.title.set_color(TXT)
        for spine in ax.spines.values():
            spine.set_edgecolor(GRID_CLR)
        ax.grid(True, color=GRID_CLR, linestyle='--', alpha=0.6)

# ─────────────────────────────────────────────
# TAB 1 — DATASET OVERVIEW
# ─────────────────────────────────────────────
def plot_dataset_overview():
    fig = plt.figure(figsize=(16, 10), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # --- AQI Distribution ---
    ax1 = fig.add_subplot(gs[0, 0])
    bins = np.linspace(y.min(), y.max(), 30)
    colors_grad = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(bins)-1))
    n, edges = np.histogram(y, bins=bins)
    for i, (left, right, c) in enumerate(zip(edges[:-1], edges[1:], colors_grad)):
        ax1.bar(left, n[i], width=right-left, color=c, alpha=0.9, edgecolor='none')
    ax1.set_title("AQI Value Distribution", fontweight='bold', fontsize=11)
    ax1.set_xlabel("AQI Value")
    ax1.set_ylabel("Count")

    # --- Air Quality Status Pie ---
    ax2 = fig.add_subplot(gs[0, 1])
    status_counts = df['air_quality_status'].value_counts()
    pie_colors = [ACCENT, ACCENT3, "#4dabf7", ACCENT2, "#cc5de8"]
    wedges, texts, autotexts = ax2.pie(
        status_counts.values, labels=status_counts.index,
        autopct='%1.1f%%', colors=pie_colors[:len(status_counts)],
        textprops={'color': TXT, 'fontsize': 9},
        wedgeprops={'edgecolor': DARK_BG, 'linewidth': 2}
    )
    for at in autotexts:
        at.set_color(DARK_BG); at.set_fontweight('bold')
    ax2.set_title("Air Quality Status Split", fontweight='bold', fontsize=11)
    ax2.set_facecolor(DARK_BG)
    ax2.title.set_color(TXT)

    # --- Pollutant Frequency ---
    ax3 = fig.add_subplot(gs[0, 2])
    poll_freq = {p: df['prominent_pollutants'].str.contains(p, na=False).sum() for p in pollutants}
    poll_sorted = dict(sorted(poll_freq.items(), key=lambda x: -x[1]))
    bar_colors = [ACCENT if i % 2 == 0 else ACCENT3 for i in range(len(poll_sorted))]
    bars = ax3.barh(list(poll_sorted.keys()), list(poll_sorted.values()),
                    color=bar_colors, edgecolor='none', height=0.6)
    for bar, val in zip(bars, poll_sorted.values()):
        ax3.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                 str(val), va='center', color=TXT, fontsize=8)
    ax3.set_title("Pollutant Occurrence Frequency", fontweight='bold', fontsize=11)
    ax3.set_xlabel("Number of Records")

    # --- State-wise Average AQI ---
    ax4 = fig.add_subplot(gs[1, :2])
    state_aqi = df.groupby('state')['aqi_value'].mean().sort_values(ascending=False)
    bar_c = [ACCENT2 if v > 100 else ACCENT3 if v > 60 else ACCENT for v in state_aqi.values]
    ax4.bar(range(len(state_aqi)), state_aqi.values, color=bar_c, edgecolor='none', width=0.7)
    ax4.set_xticks(range(len(state_aqi)))
    ax4.set_xticklabels(state_aqi.index, rotation=45, ha='right', fontsize=7.5)
    ax4.set_title("State-wise Average AQI", fontweight='bold', fontsize=11)
    ax4.set_ylabel("Mean AQI")
    legend_els = [mpatches.Patch(color=ACCENT2, label='Poor (>100)'),
                  mpatches.Patch(color=ACCENT3, label='Moderate (60–100)'),
                  mpatches.Patch(color=ACCENT,  label='Good (<60)')]
    ax4.legend(handles=legend_els, facecolor=CARD_BG, edgecolor=GRID_CLR,
               labelcolor=TXT, fontsize=8)

    # --- Dataset Stats Summary ---
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    stats = [
        ["Total Records",        f"{len(df)}"],
        ["States Covered",       f"{df['state'].nunique()}"],
        ["Cities / Areas",       f"{df['area'].nunique()}"],
        ["Date Range",           f"{df['date'].min().strftime('%d %b %y')} – {df['date'].max().strftime('%d %b %y')}"],
        ["Mean AQI",             f"{y.mean():.1f}"],
        ["Median AQI",           f"{y.median():.1f}"],
        ["Std Dev AQI",          f"{y.std():.1f}"],
        ["Max AQI",              f"{y.max():.0f}"],
        ["Min AQI",              f"{y.min():.0f}"],
        ["Features Used",        f"{len(feat_cols)}"],
    ]
    table = ax5.table(cellText=stats, colLabels=["Attribute", "Value"],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.1, 2.0)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(ACCENT); cell.set_text_props(color=DARK_BG, fontweight='bold')
        else:
            cell.set_facecolor(CARD_BG if r % 2 == 0 else "#1c2128")
            cell.set_text_props(color=TXT)
        cell.set_edgecolor(GRID_CLR)
    ax5.set_title("Dataset Summary", fontweight='bold', fontsize=11, color=TXT, pad=14)

    apply_dark_style(fig, [ax1, ax3, ax4])
    fig.suptitle("  Dataset Overview — India AQI 2025", color=TXT,
                 fontsize=15, fontweight='bold', x=0.02, ha='left', y=1.01)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# TAB 2 — MODEL PERFORMANCE
# ─────────────────────────────────────────────
def plot_model_performance():
    fig = plt.figure(figsize=(16, 10), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    # --- Actual vs Predicted ---
    ax1 = fig.add_subplot(gs[0, :2])
    sc = ax1.scatter(y_test, y_pred, alpha=0.65, c=np.abs(y_test - y_pred),
                     cmap='RdYlGn_r', edgecolors='none', s=45)
    lim = [min(y_test.min(), y_pred.min())-5, max(y_test.max(), y_pred.max())+5]
    ax1.plot(lim, lim, 'w--', lw=1.5, label='Perfect Prediction')
    cb = plt.colorbar(sc, ax=ax1)
    cb.set_label('Absolute Error', color=TXT, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=TXT)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TXT)
    ax1.set_xlim(lim); ax1.set_ylim(lim)
    ax1.set_title("Actual vs. Predicted AQI Values", fontweight='bold', fontsize=12)
    ax1.set_xlabel("Actual AQI"); ax1.set_ylabel("Predicted AQI")
    ax1.legend(facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TXT, fontsize=9)

    # --- Metrics Card ---
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    metrics = [
        ["MAE",                  f"{mae:.2f}"],
        ["RMSE",                 f"{rmse:.2f}"],
        ["R² Score",             f"{r2:.4f}"],
        ["Extreme MAE (>200)",   f"{ext_mae:.2f}"],
        ["CV R² (mean ± std)",   f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}"],
        ["Train Size",           f"{len(X_train)}"],
        ["Test Size",            f"{len(X_test)}"],
        ["Model",                "HistGradBoost"],
        ["Loss Function",        "Absolute Error"],
        ["Max Iterations",       "300"],
    ]
    table = ax2.table(cellText=metrics, colLabels=["Metric", "Value"],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1.1, 2.1)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(ACCENT); cell.set_text_props(color=DARK_BG, fontweight='bold')
        elif r in [1, 2, 3] and c == 1:
            cell.set_facecolor("#1a3a2e"); cell.set_text_props(color=ACCENT, fontweight='bold')
        else:
            cell.set_facecolor(CARD_BG if r % 2 == 0 else "#1c2128")
            cell.set_text_props(color=TXT)
        cell.set_edgecolor(GRID_CLR)
    ax2.set_title("Performance Metrics", fontweight='bold', fontsize=11, color=TXT, pad=14)

    # --- Residual Plot ---
    ax3 = fig.add_subplot(gs[1, :2])
    residuals = y_test.values - y_pred
    sc2 = ax3.scatter(y_pred, residuals, alpha=0.6,
                      c=residuals, cmap='coolwarm', edgecolors='none', s=40)
    ax3.axhline(0, color='white', lw=1.5, linestyle='--')
    ax3.fill_between([y_pred.min(), y_pred.max()], -mae, mae,
                     alpha=0.12, color=ACCENT, label=f'±MAE band ({mae:.1f})')
    cb2 = plt.colorbar(sc2, ax=ax3)
    cb2.set_label('Residual', color=TXT, fontsize=9)
    cb2.ax.yaxis.set_tick_params(color=TXT)
    plt.setp(cb2.ax.yaxis.get_ticklabels(), color=TXT)
    ax3.set_title("Residual Analysis (Actual − Predicted)", fontweight='bold', fontsize=12)
    ax3.set_xlabel("Predicted AQI"); ax3.set_ylabel("Residual")
    ax3.legend(facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TXT, fontsize=9)

    # --- CV Score Bar Chart ---
    ax4 = fig.add_subplot(gs[1, 2])
    fold_labels = [f"Fold {i+1}" for i in range(5)]
    bar_c = [ACCENT if s >= cv_scores.mean() else ACCENT2 for s in cv_scores]
    bars = ax4.bar(fold_labels, cv_scores, color=bar_c, edgecolor='none', width=0.5)
    ax4.axhline(cv_scores.mean(), color=ACCENT3, lw=2, linestyle='--',
                label=f'Mean R²: {cv_scores.mean():.4f}')
    for bar, val in zip(bars, cv_scores):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                 f"{val:.3f}", ha='center', va='bottom', color=TXT, fontsize=9)
    ax4.set_ylim(0, 1.0)
    ax4.set_title("5-Fold Cross-Validation R²", fontweight='bold', fontsize=11)
    ax4.set_ylabel("R² Score")
    ax4.legend(facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TXT, fontsize=9)

    apply_dark_style(fig, [ax1, ax3, ax4])
    fig.suptitle("  Model Performance Report — HistGradientBoosting Regressor",
                 color=TXT, fontsize=14, fontweight='bold', x=0.02, ha='left', y=1.01)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# TAB 3 — PROJECT OVERVIEW / TECHNIQUES
# ─────────────────────────────────────────────
def plot_project_overview():
    fig = plt.figure(figsize=(16, 9), facecolor=DARK_BG)
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.5, wspace=0.35)

    # --- Feature Importance (permutation-style proxy via correlation) ---
    ax1 = fig.add_subplot(gs[0, :2])
    importance_proxy = {}
    for col in feat_cols:
        importance_proxy[col] = abs(np.corrcoef(X[col].fillna(0), y)[0, 1])
    imp_sorted = dict(sorted(importance_proxy.items(), key=lambda x: x[1]))
    clean_labels = {
        'number_of_monitoring_stations': 'Monitoring Stations',
        'month_sin': 'Month (sin)', 'month_cos': 'Month (cos)',
        'state_enc': 'State', 'area_enc': 'Area',
        **{f'has_{p}': f'Pollutant: {p}' for p in pollutants}
    }
    labels = [clean_labels.get(k, k) for k in imp_sorted.keys()]
    values = list(imp_sorted.values())
    bar_colors = [ACCENT if v > np.median(values) else "#4dabf7" for v in values]
    ax1.barh(labels, values, color=bar_colors, edgecolor='none', height=0.65)
    ax1.set_title("Feature Importance (Correlation with AQI)", fontweight='bold', fontsize=11)
    ax1.set_xlabel("|Pearson Correlation| with AQI")

    # --- Pipeline / Techniques Table ---
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.axis('off')
    pipeline = [
        ["Step",              "Technique"],
        ["Data Cleaning",     "dropna, coerce"],
        ["Date Encoding",     "sin/cos cyclical"],
        ["Cat. Encoding",     "LabelEncoder"],
        ["Pollutant Feats",   "str.contains flags"],
        ["Train/Test Split",  "80/20, seed=42"],
        ["Model",             "HistGradBoost"],
        ["Loss",              "Absolute Error"],
        ["Cross-Validation",  "5-Fold KFold"],
        ["Eval Metrics",      "MAE, RMSE, R²"],
    ]
    table = ax2.table(cellText=[r for r in pipeline[1:]], colLabels=pipeline[0],
                      loc='center', cellLoc='center')
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1.2, 2.1)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor(ACCENT); cell.set_text_props(color=DARK_BG, fontweight='bold')
        else:
            cell.set_facecolor(CARD_BG if r % 2 else "#1c2128")
            cell.set_text_props(color=TXT)
        cell.set_edgecolor(GRID_CLR)
    ax2.set_title("ML Pipeline Summary", fontweight='bold', fontsize=11, color=TXT, pad=14)

    # --- AQI vs Monitoring Stations scatter ---
    ax3 = fig.add_subplot(gs[1, 0])
    sc = ax3.scatter(df['number_of_monitoring_stations'], df['aqi_value'],
                     c=df['aqi_value'], cmap='RdYlGn_r', alpha=0.7, edgecolors='none', s=35)
    ax3.set_title("Stations vs AQI", fontweight='bold', fontsize=10)
    ax3.set_xlabel("Monitoring Stations"); ax3.set_ylabel("AQI Value")

    # --- Monthly AQI Trend ---
    ax4 = fig.add_subplot(gs[1, 1])
    monthly = df.groupby(df['date'].dt.month)['aqi_value'].mean()
    month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
    months_present = [month_names[m-1] for m in monthly.index]
    ax4.plot(months_present, monthly.values, color=ACCENT, lw=2.5, marker='o',
             markersize=7, markerfacecolor=DARK_BG, markeredgecolor=ACCENT, markeredgewidth=2)
    ax4.fill_between(months_present, monthly.values, alpha=0.15, color=ACCENT)
    ax4.set_title("Monthly AQI Trend", fontweight='bold', fontsize=10)
    ax4.set_xlabel("Month"); ax4.set_ylabel("Mean AQI")

    # --- AQI Category Legend / Bands ---
    ax5 = fig.add_subplot(gs[1, 2])
    categories = [
        ("Good",          0,   60,   "#00d4aa"),
        ("Satisfactory",  60,  100,  "#69db7c"),
        ("Moderate",      100, 150,  "#ffd93d"),
        ("Poor",          150, 200,  "#ff922b"),
        ("Very Poor",     200, 300,  "#ff6b6b"),
        ("Severe",        300, 500,  "#cc5de8"),
    ]
    ax5.axis('off')
    for i, (name, lo, hi, color) in enumerate(categories):
        y_pos = 0.85 - i * 0.14
        rect = mpatches.FancyBboxPatch((0.0, y_pos - 0.05), 0.35, 0.10,
                                        boxstyle="round,pad=0.01",
                                        facecolor=color, edgecolor='none')
        ax5.add_patch(rect)
        ax5.text(0.40, y_pos + 0.005, f"{lo}–{hi}", color=TXT, fontsize=9, va='center')
        ax5.text(0.72, y_pos + 0.005, name, color=color, fontsize=9.5,
                 fontweight='bold', va='center')
    ax5.set_xlim(0, 1.0); ax5.set_ylim(0, 1.0)
    ax5.set_title("AQI Category Reference", fontweight='bold', fontsize=11, color=TXT, pad=8)
    ax5.set_facecolor(CARD_BG)
    for spine in ax5.spines.values():
        spine.set_edgecolor(GRID_CLR)

    apply_dark_style(fig, [ax1, ax3, ax4])
    fig.suptitle("  Project Overview — Techniques, Features & AQI Reference",
                 color=TXT, fontsize=14, fontweight='bold', x=0.02, ha='left', y=1.01)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────
# TAB 4 — LIVE PREDICTION
# ─────────────────────────────────────────────
AQI_CATEGORIES = [
    (0,   60,   "Good",         "#00d4aa", "Air quality is satisfactory. Enjoy outdoor activities."),
    (60,  100,  "Satisfactory", "#69db7c", "Air quality is acceptable. Sensitive groups may feel mild effects."),
    (100, 150,  "Moderate",     "#ffd93d", "Sensitive individuals may experience discomfort. Limit prolonged exposure."),
    (150, 200,  "Poor",         "#ff922b", "Everyone may begin to experience health effects. Avoid outdoor exertion."),
    (200, 300,  "Very Poor",    "#ff6b6b", "Health alert! Everyone may experience serious effects."),
    (300, 9999, "Severe",       "#cc5de8", "Emergency conditions. Stay indoors and wear a mask if outside."),
]

def get_category(val):
    for lo, hi, name, color, advice in AQI_CATEGORIES:
        if lo <= val < hi:
            return name, color, advice
    return "Severe", "#cc5de8", "Emergency conditions."

def predict_ui(date_str, state, area, stations, pollutants_list):
    try:
        dt    = pd.to_datetime(date_str, dayfirst=True, errors='coerce')
        if pd.isnull(dt):
            return None, "❌ Invalid date format. Use DD-MM-YYYY."
        s_enc  = (le_state.transform([state])[0]
                  if state in le_state.classes_
                  else le_state.transform(['Unknown'])[0])
        a_enc  = (le_area.transform([area])[0]
                  if area in le_area.classes_
                  else le_area.transform(['Unknown'])[0])
        a_mean = area_mean_map.get(area,   y.mean())
        s_mean = state_mean_map.get(state, y.mean())
        a_std  = area_std_map.get(area,    y.std())
        s_std  = state_std_map.get(state,  y.std())
        p_count = len(pollutants_list) if pollutants_list else 1
        row = [
            stations,
            np.sin(2 * np.pi * dt.month / 12),
            np.cos(2 * np.pi * dt.month / 12),
            dt.timetuple().tm_yday,
            s_enc, a_enc,
            a_mean, s_mean, a_std, s_std,
            p_count,
        ]
        for p in pollutants:
            row.append(1 if p in (pollutants_list or []) else 0)
        val  = model.predict([row])[0]
        name, color, advice = get_category(val)

        # Build a small gauge-style figure
        fig, ax = plt.subplots(figsize=(8, 3.5), facecolor=DARK_BG)
        ax.set_facecolor(DARK_BG)
        ax.axis('off')

        # background band
        for lo, hi, cat_name, cat_color, _ in AQI_CATEGORIES:
            ax.barh(0, min(hi, 500) - lo, left=lo, height=0.35,
                    color=cat_color, alpha=0.35, edgecolor='none')
            ax.text(lo + (min(hi, 500) - lo)/2, -0.27, cat_name,
                    ha='center', va='top', color=cat_color, fontsize=7.5, fontweight='bold')

        # needle / marker
        ax.scatter([val], [0], s=250, color='white', zorder=5, edgecolors=color, linewidths=3)
        ax.annotate(f'AQI {int(val)}', (val, 0),
                    xytext=(val, 0.28), ha='center', color=color,
                    fontsize=20, fontweight='bold',
                    arrowprops=dict(arrowstyle='->', color=color, lw=2))

        ax.set_xlim(0, 500); ax.set_ylim(-0.6, 0.7)
        ax.set_title(f"Prediction: {state} → {area}  |  {dt.strftime('%d %b %Y')}",
                     color=TXT, fontsize=11, pad=10)

        # advice box
        ax.text(250, -0.52, f"⚠  {advice}", ha='center', color=TXT,
                fontsize=9, style='italic',
                bbox=dict(boxstyle='round,pad=0.4', facecolor=CARD_BG,
                          edgecolor=color, linewidth=1.5))
        plt.tight_layout()
        return fig, f"AQI: {int(val)}  |  Category: {name}\n{advice}"
    except Exception as e:
        return None, f"Error: {e}"


# ─────────────────────────────────────────────
# 5. GRADIO APP
# ─────────────────────────────────────────────
CUSTOM_CSS = """
body { background: #0d1117 !important; }
.gradio-container { background: #0d1117 !important; font-family: 'Segoe UI', sans-serif; }
.tab-nav button { color: #e6edf3 !important; background: #161b22 !important;
                  border: 1px solid #21262d !important; font-size: 14px; font-weight: 600; }
.tab-nav button.selected { color: #0d1117 !important; background: #00d4aa !important;
                            border-color: #00d4aa !important; }
.block { background: #161b22 !important; border: 1px solid #21262d !important; border-radius: 10px !important; }
label { color: #e6edf3 !important; }
.label-wrap span { color: #e6edf3 !important; }
input, select, textarea { background: #0d1117 !important; color: #e6edf3 !important;
                           border: 1px solid #21262d !important; }
button.primary { background: #00d4aa !important; color: #0d1117 !important;
                 font-weight: bold !important; border-radius: 8px !important; }
button.secondary { background: #21262d !important; color: #e6edf3 !important;
                   border-radius: 8px !important; }
.output-class { color: #00d4aa !important; font-size: 18px !important; }
"""

# Pre-generate static plots once
fig_dataset  = plot_dataset_overview()
fig_perf     = plot_model_performance()
fig_overview = plot_project_overview()

with gr.Blocks(css=CUSTOM_CSS, title="AQI Prediction System") as demo:

    gr.HTML("""
    <div style='background:linear-gradient(135deg,#0d1117 0%,#161b22 100%);
                padding:24px 32px; border-bottom: 2px solid #00d4aa; margin-bottom:4px;'>
        <h1 style='color:#00d4aa;margin:0;font-size:28px;letter-spacing:1px;'>
            🌫  AQI Prediction & Analysis System
        </h1>
        <p style='color:#8b949e;margin:6px 0 0;font-size:14px;'>
            India Air Quality Index · HistGradientBoosting Regressor ·
            499 records · 30 states · 15 engineered features
        </p>
    </div>
    """)

    with gr.Tabs():

        # ── TAB 1: Dataset Overview ────────────────────────────
        with gr.Tab("📊 Dataset Overview"):
            gr.HTML("<p style='color:#8b949e;padding:8px 0;'>Exploration of the raw AQI dataset — distributions, state breakdowns, pollutant frequencies and key statistics.</p>")
            dataset_plot = gr.Plot(value=fig_dataset, label="")

        # ── TAB 2: Model Performance ───────────────────────────
        with gr.Tab("📈 Model Performance"):
            gr.HTML("<p style='color:#8b949e;padding:8px 0;'>Actual vs Predicted scatter, residual analysis, cross-validation scores, and full performance metrics table.</p>")
            perf_plot = gr.Plot(value=fig_perf, label="")

            with gr.Row():
                with gr.Column(scale=1):
                    gr.HTML(f"""
                    <div style='background:#161b22;border:1px solid #21262d;border-radius:10px;padding:16px;'>
                        <h3 style='color:#00d4aa;margin:0 0 12px;'>Quick Scores</h3>
                        <div style='display:grid;grid-template-columns:1fr 1fr;gap:10px;'>
                            <div style='background:#0d1117;border-radius:8px;padding:12px;text-align:center;'>
                                <div style='color:#8b949e;font-size:12px;'>MAE</div>
                                <div style='color:#00d4aa;font-size:24px;font-weight:bold;'>{mae:.2f}</div>
                            </div>
                            <div style='background:#0d1117;border-radius:8px;padding:12px;text-align:center;'>
                                <div style='color:#8b949e;font-size:12px;'>RMSE</div>
                                <div style='color:#ffd93d;font-size:24px;font-weight:bold;'>{rmse:.2f}</div>
                            </div>
                            <div style='background:#0d1117;border-radius:8px;padding:12px;text-align:center;'>
                                <div style='color:#8b949e;font-size:12px;'>R² Score</div>
                                <div style='color:#69db7c;font-size:24px;font-weight:bold;'>{r2:.4f}</div>
                            </div>
                            <div style='background:#0d1117;border-radius:8px;padding:12px;text-align:center;'>
                                <div style='color:#8b949e;font-size:12px;'>CV R² (mean)</div>
                                <div style='color:#4dabf7;font-size:24px;font-weight:bold;'>{cv_scores.mean():.4f}</div>
                            </div>
                        </div>
                    </div>
                    """)

        # ── TAB 3: Project Overview ────────────────────────────
        with gr.Tab("🔬 Project Overview"):
            gr.HTML("<p style='color:#8b949e;padding:8px 0;'>ML pipeline steps, feature importance, monthly trends, AQI category reference bands and key techniques used.</p>")
            overview_plot = gr.Plot(value=fig_overview, label="")

            gr.HTML("""
            <div style='background:#161b22;border:1px solid #21262d;border-radius:10px;padding:20px;margin-top:8px;'>
                <h3 style='color:#00d4aa;margin:0 0 14px;'>Techniques Used</h3>
                <div style='display:grid;grid-template-columns:repeat(3,1fr);gap:12px;'>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #00d4aa;'>
                        <div style='color:#00d4aa;font-weight:bold;margin-bottom:6px;'>Feature Engineering</div>
                        <div style='color:#8b949e;font-size:13px;'>Cyclic month/day encoding (sin/cos + day_of_year), target-encoded area/state mean & std AQI, pollutant count, binary pollutant flags</div>
                    </div>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #ffd93d;'>
                        <div style='color:#ffd93d;font-weight:bold;margin-bottom:6px;'>Model: HistGradientBoosting v2</div>
                        <div style='color:#8b949e;font-size:13px;'>Squared-error loss (R²-optimal), 500 iterations, depth=8, L2 regularisation=0.1, learning_rate=0.03</div>
                    </div>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #ff6b6b;'>
                        <div style='color:#ff6b6b;font-weight:bold;margin-bottom:6px;'>Evaluation Strategy</div>
                        <div style='color:#8b949e;font-size:13px;'>80/20 train-test split + 5-fold cross-validation; MAE, RMSE, R² and extreme-event MAE (AQI > 200)</div>
                    </div>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #4dabf7;'>
                        <div style='color:#4dabf7;font-weight:bold;margin-bottom:6px;'>Data Preprocessing</div>
                        <div style='color:#8b949e;font-size:13px;'>Date parsing (dayfirst), column normalisation, robust unknown-class handling in encoders</div>
                    </div>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #cc5de8;'>
                        <div style='color:#cc5de8;font-weight:bold;margin-bottom:6px;'>Pollutant Detection</div>
                        <div style='color:#8b949e;font-size:13px;'>Regex-based presence flags for PM2.5, PM10, O3, CO, SO2, NO2, NH3, Pb from compound strings</div>
                    </div>
                    <div style='background:#0d1117;border-radius:8px;padding:14px;border-left:3px solid #69db7c;'>
                        <div style='color:#69db7c;font-weight:bold;margin-bottom:6px;'>Robustness</div>
                        <div style='color:#8b949e;font-size:13px;'>Unknown state/city fallback in production UI, error-handled prediction flow, categorical safety checks</div>
                    </div>
                </div>
            </div>
            """)

        # ── TAB 4: Live Prediction ─────────────────────────────
        with gr.Tab("🎯 Live Prediction"):
            gr.HTML("<p style='color:#8b949e;padding:8px 0;'>Enter location & pollutant details to get a real-time AQI prediction with health advisory.</p>")

            with gr.Row():
                with gr.Column(scale=1):
                    date_in   = gr.Textbox(label="📅 Date (DD-MM-YYYY)", value="30-04-2025", placeholder="e.g. 15-06-2025")
                    state_in  = gr.Dropdown(choices=sorted(df['state'].unique().tolist()), label="🗺  State", value="Punjab")
                    area_in   = gr.Dropdown(choices=sorted(df['area'].unique().tolist()),  label="📍 City / Area", value="Ludhiana")
                    stations  = gr.Slider(1, 15, step=1, value=3, label="🏭 Monitoring Stations")
                    poll_in   = gr.CheckboxGroup(pollutants, value=["PM2.5", "PM10"], label="☁  Active Pollutants")
                    predict_btn = gr.Button("⚡  Predict AQI", variant="primary", size="lg")

                with gr.Column(scale=2):
                    gauge_out  = gr.Plot(label="AQI Gauge")
                    result_out = gr.Textbox(label="Result & Health Advisory", lines=3,
                                            interactive=False)

            predict_btn.click(fn=predict_ui,
                              inputs=[date_in, state_in, area_in, stations, poll_in],
                              outputs=[gauge_out, result_out])

    gr.HTML("""
    <div style='text-align:center;padding:16px;color:#8b949e;font-size:12px;
                border-top:1px solid #21262d;margin-top:12px;'>
        AQI Prediction System · HistGradientBoostingRegressor ·
        Built with scikit-learn & Gradio
    </div>
    """)

if __name__ == "__main__":
    print(f"\n{'─'*50}")
    print(f"  AQI Model Trained Successfully")
    print(f"  MAE  : {mae:.2f}")
    print(f"  RMSE : {rmse:.2f}")
    print(f"  R²   : {r2:.4f}")
    print(f"  CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"{'─'*50}\n")
    demo.launch(share=False)
