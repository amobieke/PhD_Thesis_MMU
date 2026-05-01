#!/usr/bin/env python3
"""
visualize_results.py
Replicates Fig 2, Fig 3, Fig 4, Table 1 and Table 2 from:
  "Day-Ahead Electricity Price Forecasting Based on MAMBA" (ICETAC 2025)
Dataset: Singapore USEP, January-October 2022
Split:   70% train / 20% validation / 10% test
Side-by-side: paper reported values vs our reproduced results.
"""

import sys, os, platform
os.environ['PYTHONUNBUFFERED'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd
import torch

if platform.system() == 'Linux':
    root = Path('/mnt/c/Users/25874541/OneDrive - MMU')
else:
    root = Path(r'C:\Users\25874541\OneDrive - MMU')

sys.path.insert(0, str(root))
import training_run as tr

tr.DATA_PATH    = root / 'Downloads' / 'USEP_Combined_2021_to_2026.csv'
tr.HOLIDAY_PATH = root / 'singapore_public_holidays_2022.json'
tr.WEATHER_PATH = root / 'singapore_weather_2022_01_10.json'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tr.DEVICE = DEVICE
print(f'Device: {DEVICE}', flush=True)

BATCH   = 128
EPOCHS  = 150
PATIENCE = 25
LR      = 5e-4
SHOW_N  = 100   # timesteps displayed in Figs 3 & 4

# ── Paper reference values (Table 1 & Table 2) ───────────────────────────────
PAPER_T1 = {
    'ARIMA':       (27.50, 23.69, 17.82),
    'BiLSTM':      (23.15, 20.25, 17.27),
    'Transformer': (16.95, 14.63, 12.95),
    'MAMBA':       (11.07,  8.78,  7.28),
}
PAPER_T2 = {
    'ARIMA':       (39.40, 40.78, 23.48),
    'BiLSTM':      (26.49, 28.37, 17.61),
    'Transformer': (14.87, 18.77, 11.70),
    'MAMBA':       (11.11, 13.14,  7.21),
}

MODELS_ORDER = ['ARIMA', 'BiLSTM', 'Transformer', 'MAMBA']
COLORS = {
    'True Values':  '#111111',
    'ARIMA':        '#2196F3',
    'BiLSTM':       '#FF5722',
    'Transformer':  '#4CAF50',
    'MAMBA':        '#9C27B0',
}
LINESTYLES = {
    'True Values': '-', 'ARIMA': '--',
    'BiLSTM': '-.', 'Transformer': ':', 'MAMBA': '-',
}
LINEWIDTHS = {
    'True Values': 1.5, 'ARIMA': 1.2,
    'BiLSTM': 1.2, 'Transformer': 1.2, 'MAMBA': 1.8,
}


# ─────────────────────────────────────────────────────────────────────────────
# Inverse transform helper
# ─────────────────────────────────────────────────────────────────────────────
def inv(arr, scaler_y):
    return np.expm1(scaler_y.inverse_transform(
        np.array(arr).reshape(-1, 1)).flatten())


# ─────────────────────────────────────────────────────────────────────────────
# Train all models and return predictions + metrics for a given split
# ─────────────────────────────────────────────────────────────────────────────
def train_all(X_tr, y_tr, X_val, y_val, X_tst, y_tst,
              adj, num_features, scaler_y, label=''):

    tr_loader  = tr.make_loader(X_tr,  y_tr,  BATCH, shuffle=True)
    val_loader = tr.make_loader(X_val, y_val, BATCH, shuffle=False)
    tst_loader = tr.make_loader(X_tst, y_tst, BATCH, shuffle=False)
    val_only   = tr.make_loader(X_val, y_val, BATCH, shuffle=False)

    true_tst = inv(y_tst, scaler_y)
    true_val = inv(y_val, scaler_y)

    preds_tst, preds_val = {}, {}
    metrics_tst, metrics_val = {}, {}

    preds_tst['True Values'] = true_tst
    preds_val['True Values'] = true_val

    # ── MAMBA ──────────────────────────────────────────────────────────────
    print(f'  [{label}] Training MAMBA ...', flush=True)
    m = tr.GraphMAMBAForecast(num_features, adj,
                               hidden_dim=64, num_blocks=2,
                               num_heads=4, d_state=16)
    m = tr.train_model(m, tr_loader, val_loader,
                        lr=LR, epochs=EPOCHS, patience=PATIENCE, device=DEVICE)
    p_tst = inv(tr.predict(m, tst_loader, device=DEVICE), scaler_y)
    p_val = inv(tr.predict(m, val_only,   device=DEVICE), scaler_y)
    preds_tst['MAMBA'] = p_tst;  metrics_tst['MAMBA'] = tr.evaluate_predictions(true_tst, p_tst)
    preds_val['MAMBA'] = p_val;  metrics_val['MAMBA'] = tr.evaluate_predictions(true_val, p_val)
    print(f'  [{label}] MAMBA  test={metrics_tst["MAMBA"]}', flush=True)
    print(f'  [{label}] MAMBA   val={metrics_val["MAMBA"]}', flush=True)

    # ── BiLSTM ─────────────────────────────────────────────────────────────
    print(f'  [{label}] Training BiLSTM ...', flush=True)
    m = tr.BiLSTMForecast(num_features, hidden_dim=64, num_layers=2)
    m = tr.train_model(m, tr_loader, val_loader,
                        lr=LR, epochs=EPOCHS, patience=PATIENCE, device=DEVICE)
    p_tst = inv(tr.predict(m, tst_loader, device=DEVICE), scaler_y)
    p_val = inv(tr.predict(m, val_only,   device=DEVICE), scaler_y)
    preds_tst['BiLSTM'] = p_tst;  metrics_tst['BiLSTM'] = tr.evaluate_predictions(true_tst, p_tst)
    preds_val['BiLSTM'] = p_val;  metrics_val['BiLSTM'] = tr.evaluate_predictions(true_val, p_val)
    print(f'  [{label}] BiLSTM  test={metrics_tst["BiLSTM"]}', flush=True)
    print(f'  [{label}] BiLSTM   val={metrics_val["BiLSTM"]}', flush=True)

    # ── Transformer ────────────────────────────────────────────────────────
    print(f'  [{label}] Training Transformer ...', flush=True)
    m = tr.TransformerForecast(num_features, hidden_dim=64,
                                num_layers=2, num_heads=4)
    m = tr.train_model(m, tr_loader, val_loader,
                        lr=LR, epochs=EPOCHS, patience=PATIENCE, device=DEVICE)
    p_tst = inv(tr.predict(m, tst_loader, device=DEVICE), scaler_y)
    p_val = inv(tr.predict(m, val_only,   device=DEVICE), scaler_y)
    preds_tst['Transformer'] = p_tst;  metrics_tst['Transformer'] = tr.evaluate_predictions(true_tst, p_tst)
    preds_val['Transformer'] = p_val;  metrics_val['Transformer'] = tr.evaluate_predictions(true_val, p_val)
    print(f'  [{label}] Transformer  test={metrics_tst["Transformer"]}', flush=True)
    print(f'  [{label}] Transformer   val={metrics_val["Transformer"]}', flush=True)

    # ── ARIMA ──────────────────────────────────────────────────────────────
    print(f'  [{label}] Training ARIMA ...', flush=True)
    try:
        from statsmodels.tsa.arima.model import ARIMA as ARIMAModel
        train_series = inv(y_tr, scaler_y)
        fit = ARIMAModel(train_series, order=(5, 1, 0)).fit()
        fc = np.asarray(fit.forecast(steps=len(y_val) + len(y_tst)))
        p_val = fc[:len(y_val)]
        p_tst = fc[len(y_val):]
    except Exception as e:
        print(f'  ARIMA failed: {e}', flush=True)
        mean_val = inv(y_tr, scaler_y).mean()
        p_tst = np.full(len(y_tst), mean_val)
        p_val = np.full(len(y_val), mean_val)
    preds_tst['ARIMA'] = p_tst;  metrics_tst['ARIMA'] = tr.evaluate_predictions(true_tst, p_tst)
    preds_val['ARIMA'] = p_val;  metrics_val['ARIMA'] = tr.evaluate_predictions(true_val, p_val)
    print(f'  [{label}] ARIMA  test={metrics_tst["ARIMA"]}', flush=True)
    print(f'  [{label}] ARIMA   val={metrics_val["ARIMA"]}', flush=True)

    return preds_tst, preds_val, metrics_tst, metrics_val


# ─────────────────────────────────────────────────────────────────────────────
# [1/5] Load Jan-Oct 2022 data
# ─────────────────────────────────────────────────────────────────────────────
print('\n[1/5] Loading January-October 2022 data ...', flush=True)
holiday_df = tr.load_holiday_data(tr.HOLIDAY_PATH)
weather_df = tr.load_weather_data(tr.WEATHER_PATH)

df = tr.load_singapore_electricity_data(
    tr.DATA_PATH, datetime_col='DATE', period_col=tr.PERIOD_COL,
    target_col=tr.TARGET_COL, start_date='2022-01-01', end_date='2022-10-31')
df = tr.merge_weather_and_holidays(df, holiday_df, weather_df)

target_raw = pd.to_numeric(df[tr.TARGET_COL], errors='coerce').fillna(0).values
print(f'  Rows: {len(df)}, price range: [{target_raw.min():.1f}, {target_raw.max():.1f}] $/MWh', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# [2/5] Preprocess & split  (70/20/10)
# ─────────────────────────────────────────────────────────────────────────────
print('\n[2/5] Preprocessing — 70% train / 20% val / 10% test ...', flush=True)
X, y, adj, feat_cols, scaler_X, scaler_y, target_raw_full = tr.preprocess_features(
    df, target_col=tr.TARGET_COL,
    seq_len=tr.SEQ_LEN, pearson_threshold=tr.PEARSON_THRESHOLD)

(X_tr, y_tr), (X_val, y_val), (X_tst, y_tst) = tr.train_val_test_split(X, y)
nf = X.shape[2]
print(f'  Sequences: Train={len(X_tr)}, Val={len(X_val)}, Test={len(X_tst)}, Features={nf}', flush=True)
print(f'  Test price range (original): [{inv(y_tst, scaler_y).min():.1f}, {inv(y_tst, scaler_y).max():.1f}] $/MWh', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# [3/5] Train all models
# ─────────────────────────────────────────────────────────────────────────────
print('\n[3/5] Training all models ...', flush=True)
preds_tst, preds_val, metrics_tst, metrics_val = train_all(
    X_tr, y_tr, X_val, y_val, X_tst, y_tst,
    adj, nf, scaler_y, label='Jan-Oct')


# ─────────────────────────────────────────────────────────────────────────────
# Build comparison DataFrames
# ─────────────────────────────────────────────────────────────────────────────
def make_table(ours_dict, paper_dict):
    rows = []
    for model in MODELS_ORDER:
        m = ours_dict.get(model, {})
        p = paper_dict.get(model, (None, None, None))
        rows.append({
            'Model':          model,
            'RMSE (Ours)':    round(m.get('RMSE',    0), 2),
            'MAE (Ours)':     round(m.get('MAE',     0), 2),
            'MAPE% (Ours)':   round(m.get('MAPE(%)', 0), 2),
            'RMSE (Paper)':   p[0],
            'MAE (Paper)':    p[1],
            'MAPE% (Paper)':  p[2],
        })
    return pd.DataFrame(rows)

table1_df = make_table(metrics_tst, PAPER_T1)   # test set  → Table 1
table2_df = make_table(metrics_val, PAPER_T2)   # val set   → Table 2

print('\nTable 1 (10% Test set):\n',  table1_df.to_string(index=False), flush=True)
print('\nTable 2 (20% Val set):\n',   table2_df.to_string(index=False), flush=True)

table1_df.to_csv(root / 'table1_comparison.csv', index=False)
table2_df.to_csv(root / 'table2_comparison.csv', index=False)


# ─────────────────────────────────────────────────────────────────────────────
# [4/5] Generate figures
# ─────────────────────────────────────────────────────────────────────────────
print('\n[4/5] Generating figures ...', flush=True)

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.labelsize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'figure.dpi': 150,
})


def plot_predictions(ax, preds, n=SHOW_N, title='', note=''):
    t = np.arange(n)
    for name in ['True Values'] + MODELS_ORDER:
        if name not in preds:
            continue
        arr = preds[name][:n]
        ax.plot(t, arr, label=name,
                color=COLORS[name],
                linestyle=LINESTYLES[name],
                linewidth=LINEWIDTHS[name], alpha=0.9)
    ax.set_xlabel('Timestamp / 30 min')
    ax.set_ylabel('Electricity price ($/MWh)')
    ax.set_title(title, fontweight='bold')
    ax.legend(loc='upper right', framealpha=0.85, ncol=2)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    if note:
        ax.annotate(note, xy=(0.02, 0.06), xycoords='axes fraction',
                    fontsize=7.5, color='#555', style='italic',
                    bbox=dict(boxstyle='round,pad=0.3', fc='#fffde7', alpha=0.8))


def render_table(ax, df, title, highlight='MAMBA'):
    ax.axis('off')
    cols = list(df.columns)
    cell_text = [[str(v) for v in row] for row in df.values]
    row_colors = [
        ['#EDE7F6' if row[0] == highlight else '#FAFAFA'] * len(cols)
        for row in df.values
    ]
    tbl = ax.table(cellText=cell_text, colLabels=cols,
                   cellLoc='center', loc='center',
                   cellColours=row_colors)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.6)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor('#2C3E50')
            cell.set_text_props(color='white', fontweight='bold')
        cell.set_edgecolor('#cccccc')
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)


# ── Paper annotation helper ──────────────────────────────────────────────────
def paper_metrics_panel(ax, paper_dict, title):
    lines = ['Paper reported metrics:']
    for m, (rmse, mae, mape) in paper_dict.items():
        lines.append(f'  {m:<12}  RMSE={rmse:<6}  MAE={mae:<6}  MAPE={mape}%')
    ax.annotate('\n'.join(lines),
                xy=(0.5, 0.5), xycoords='axes fraction',
                ha='center', va='center', fontsize=8.5,
                fontfamily='monospace',
                bbox=dict(boxstyle='round,pad=0.7', fc='#E3F2FD', alpha=0.92))
    ax.set_title(title, fontweight='bold')
    ax.axis('off')


# ── MASTER FIGURE ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 26))
fig.suptitle(
    'Day-Ahead Electricity Price Forecasting — Paper vs. Our Replication\n'
    '"Day-Ahead Electricity Price Forecasting Based on MAMBA" (ICETAC 2025)'
    '  |  Dataset: Singapore USEP Jan–Oct 2022  |  Split: 70/20/10',
    fontsize=12, fontweight='bold', y=0.998)

gs = gridspec.GridSpec(4, 2, figure=fig,
                       hspace=0.55, wspace=0.25,
                       height_ratios=[1.2, 1.0, 1.0, 1.1])

# ── Row 0: Fig 2 — Price time series ─────────────────────────────────────────
ax_f2l = fig.add_subplot(gs[0, 0])
ax_f2r = fig.add_subplot(gs[0, 1])

for ax, tag in [(ax_f2l, 'Paper'), (ax_f2r, 'Ours')]:
    ax.plot(target_raw, color='#1565C0', linewidth=0.55, alpha=0.85)
    ax.set_xlabel('Time point (30-min intervals)')
    ax.set_ylabel('Electricity price ($/MWh)')
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3, linewidth=0.4)
    ax.set_title(f'Fig 2 — {tag}: Day-Ahead Electricity Prices\n'
                 f'Singapore Power Market (Jan–Oct 2022)', fontweight='bold')

ax_f2l.annotate('Paper reports:\nMin ≈$52.48/MWh\nMax ≈$4500/MWh',
                xy=(0.02, 0.84), xycoords='axes fraction', fontsize=7.5,
                color='#444', style='italic',
                bbox=dict(boxstyle='round,pad=0.3', fc='#fffde7', alpha=0.85))
ax_f2r.annotate(f'Our data:\nMin ${target_raw.min():.0f}/MWh\n'
                f'Max ${target_raw.max():.0f}/MWh\nRows: {len(target_raw):,}',
                xy=(0.02, 0.84), xycoords='axes fraction', fontsize=7.5,
                color='#444', style='italic',
                bbox=dict(boxstyle='round,pad=0.3', fc='#fffde7', alpha=0.85))

# ── Row 1: Fig 3 — Test set predictions (10%) ────────────────────────────────
ax_f3l = fig.add_subplot(gs[1, 0])
ax_f3r = fig.add_subplot(gs[1, 1])

paper_metrics_panel(ax_f3l, PAPER_T1,
    'Fig 3 — Paper: Model Comparison on Test Set\n(Jan–Oct 2022, last 10%)')

tst_price_min = preds_tst['True Values'].min()
tst_price_max = preds_tst['True Values'].max()
plot_predictions(ax_f3r, preds_tst, n=SHOW_N,
    title=f'Fig 3 — Ours: Model Comparison on Test Set (first {SHOW_N} steps)\n'
          f'Test price range: [{tst_price_min:.0f}, {tst_price_max:.0f}] $/MWh')

# ── Row 2: Fig 4 — Validation set predictions (20%) ─────────────────────────
ax_f4l = fig.add_subplot(gs[2, 0])
ax_f4r = fig.add_subplot(gs[2, 1])

paper_metrics_panel(ax_f4l, PAPER_T2,
    'Fig 4 — Paper: Model Comparison on Validation Set\n(Jan–Oct 2022, 20% val)')

val_price_min = preds_val['True Values'].min()
val_price_max = preds_val['True Values'].max()
plot_predictions(ax_f4r, preds_val, n=SHOW_N,
    title=f'Fig 4 — Ours: Model Comparison on Validation Set (first {SHOW_N} steps)\n'
          f'Val price range: [{val_price_min:.0f}, {val_price_max:.0f}] $/MWh')

# ── Row 3: Tables 1 & 2 ───────────────────────────────────────────────────────
ax_t1 = fig.add_subplot(gs[3, 0])
ax_t2 = fig.add_subplot(gs[3, 1])
render_table(ax_t1, table1_df,
             'Table 1 — Test Set Metrics (Paper vs Ours)\nJan–Oct 2022, last 10%')
render_table(ax_t2, table2_df,
             'Table 2 — Validation Set Metrics (Paper vs Ours)\nJan–Oct 2022, 20% val')

master_path = root / 'paper_comparison_all_figures.png'
fig.savefig(str(master_path), bbox_inches='tight', dpi=150)
plt.close(fig)
print(f'  Saved master figure → {master_path}', flush=True)


# ── Individual high-res figures ───────────────────────────────────────────────

# Fig 2
fig2, ax = plt.subplots(figsize=(11, 4))
ax.plot(target_raw, color='#1565C0', linewidth=0.6, alpha=0.9)
ax.set_xlabel('Time point (30-min intervals)')
ax.set_ylabel('Electricity price ($/MWh)')
ax.set_title('Fig 2 — Day-ahead Electricity Prices, Singapore Power Market (Jan–Oct 2022)')
ax.set_ylim(bottom=0)
ax.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(str(root / 'fig2_price_timeseries.png'), dpi=150)
plt.close(fig2)

# Fig 3 — test set
fig3, ax = plt.subplots(figsize=(11, 5))
plot_predictions(ax, preds_tst, n=SHOW_N,
    title='Fig 3 — Comparison of different models (Test set, Jan–Oct 2022, last 10%)')
fig3.tight_layout()
fig3.savefig(str(root / 'fig3_model_comparison_test.png'), dpi=150)
plt.close(fig3)

# Fig 4 — validation set
fig4, ax = plt.subplots(figsize=(11, 5))
plot_predictions(ax, preds_val, n=SHOW_N,
    title='Fig 4 — Comparison of different models in validation (Val set, Jan–Oct 2022, 20% val)')
fig4.tight_layout()
fig4.savefig(str(root / 'fig4_model_comparison_val.png'), dpi=150)
plt.close(fig4)

# Tables standalone
fig_tbl, (axl, axr) = plt.subplots(1, 2, figsize=(16, 4))
render_table(axl, table1_df, 'Table 1 — Test Set Evaluation (Jan–Oct 2022, 10% test)')
render_table(axr, table2_df, 'Table 2 — Validation Evaluation (Jan–Oct 2022, 20% val)')
fig_tbl.suptitle('Model Performance: Our Replication vs. Paper (ICETAC 2025)',
                 fontsize=12, fontweight='bold')
fig_tbl.tight_layout()
fig_tbl.savefig(str(root / 'tables_comparison.png'), dpi=150)
plt.close(fig_tbl)


# ─────────────────────────────────────────────────────────────────────────────
print('\n[5/5] All outputs saved:', flush=True)
for fname in [
    'fig2_price_timeseries.png',
    'fig3_model_comparison_test.png',
    'fig4_model_comparison_val.png',
    'tables_comparison.png',
    'paper_comparison_all_figures.png',
    'table1_comparison.csv',
    'table2_comparison.csv',
]:
    p = root / fname
    status = 'OK' if p.exists() else 'MISSING'
    print(f'  [{status}] {p}', flush=True)
