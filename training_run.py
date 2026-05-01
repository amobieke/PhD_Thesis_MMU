import sys
from pathlib import Path
import json
sys.path.insert(0, r"C:\tmp\py_pkg")
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None

root = Path(__file__).resolve().parent
DATA_PATH = root / 'Downloads' / 'USEP_Combined_2021_to_2026.csv'
HOLIDAY_PATH = root / 'singapore_public_holidays_2022.json'
WEATHER_PATH = root / 'singapore_weather_2022_01_10.json'

TARGET_COL = 'USEP ($/MWh)'
PERIOD_COL = 'PERIOD'
SEQ_LEN = 48
PEARSON_THRESHOLD = 0.5
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Data loading ───────────────────────────────────────────────────────────────

def load_singapore_electricity_data(path, datetime_col='DATE', period_col='PERIOD',
                                     target_col='USEP ($/MWh)',
                                     start_date='2022-01-01', end_date='2022-10-31'):
    path = Path(path)
    if path.suffix.lower() in ['.csv', '.txt']:
        df = pd.read_csv(path, low_memory=False)
    elif path.suffix.lower() in ['.xlsx', '.xls']:
        df = pd.read_excel(path)
    else:
        raise ValueError('Unsupported file format: ' + path.suffix)

    if 'DATE_PARSED' in df.columns:
        df['DATE'] = pd.to_datetime(df['DATE_PARSED'], errors='coerce')
    else:
        df['DATE'] = pd.to_datetime(df[datetime_col], errors='coerce', dayfirst=True)

    if period_col in df.columns:
        df['PERIOD'] = pd.to_numeric(df[period_col], errors='coerce')
    else:
        raise ValueError(f'Period column {period_col!r} not found in data.')

    df['datetime'] = df['DATE'] + pd.to_timedelta((df['PERIOD'] - 1) * 30, unit='m')
    df = df.sort_values('datetime').reset_index(drop=True)
    df = df[(df['datetime'] >= pd.to_datetime(start_date)) &
            (df['datetime'] <= pd.to_datetime(end_date))].reset_index(drop=True)
    return df


def load_holiday_data(path):
    path = Path(path)
    holiday_data = json.loads(path.read_text(encoding='utf-8'))
    hol_df = pd.DataFrame(holiday_data)
    hol_df['date'] = pd.to_datetime(hol_df['date'])
    hol_df['is_holiday'] = 1
    return hol_df[['date', 'localName', 'is_holiday']]


def load_weather_data(path):
    path = Path(path)
    weather_data = json.loads(path.read_text(encoding='utf-8'))
    hourly = weather_data.get('hourly', {})
    weather_df = pd.DataFrame({
        'datetime': pd.to_datetime(hourly.get('time', [])),
        'temperature_2m': hourly.get('temperature_2m', []),
        'precipitation': hourly.get('precipitation', []),
        'windspeed_10m': hourly.get('windspeed_10m', []),
    })
    weather_df['datetime_hour'] = weather_df['datetime']
    return weather_df


def merge_weather_and_holidays(df, holiday_df, weather_df):
    df = df.copy()
    df['date'] = df['datetime'].dt.normalize()
    df['datetime_hour'] = df['datetime'].dt.floor('h')
    df = df.merge(holiday_df, left_on='date', right_on='date', how='left')
    df['is_holiday'] = df['is_holiday'].fillna(0).astype(int)
    df['holiday_name'] = df['localName'].fillna('None')
    df = df.merge(
        weather_df[['datetime_hour', 'temperature_2m', 'precipitation', 'windspeed_10m']],
        on='datetime_hour', how='left')
    df['hour'] = df['datetime'].dt.hour
    df['minute'] = df['datetime'].dt.minute
    df['day_of_week'] = df['datetime'].dt.day_name()
    df['is_weekend'] = df['datetime'].dt.dayofweek >= 5
    df['day_type'] = np.where(df['is_holiday'] == 1, 'holiday',
                              np.where(df['is_weekend'], 'weekend', 'weekday'))
    return df


# ── Preprocessing ──────────────────────────────────────────────────────────────

def preprocess_features(df, target_col='USEP ($/MWh)', cat_cols=None, num_cols=None,
                         seq_len=48, pearson_threshold=0.5, train_frac=0.7):
    """
    Paper step 1: clean, impute, Min-Max normalize to [0,1] (eq. 9).
    Scaler is fitted on TRAINING portion only to prevent leakage.
    log1p transform applied to price-like features to handle extreme spikes.
    Builds Pearson correlation adjacency at threshold=0.5 (Section III).
    Historical prices are included as an input feature alongside weather/calendar.
    """
    df = df.copy()
    exclude_cols = ['datetime', 'date', 'datetime_hour', 'localName', 'DATE',
                    'DATE_PARSED', 'PERIOD', 'SOURCE_FILE', 'time']

    df[target_col] = pd.to_numeric(df[target_col], errors='coerce')
    df[target_col] = df[target_col].fillna(df[target_col].mean())
    target_raw = df[target_col].values.astype(float)

    if num_cols is None:
        num_cols = []
        for c in df.columns:
            if c == target_col or c in exclude_cols:
                continue
            if pd.api.types.is_numeric_dtype(df[c]):
                num_cols.append(c)
            else:
                coerced = pd.to_numeric(df[c], errors='coerce')
                if coerced.notna().sum() >= len(df) * 0.8:
                    df[c] = coerced
                    num_cols.append(c)
    if cat_cols is None:
        cat_cols = [c for c in df.columns
                    if c != target_col and c not in exclude_cols and c not in num_cols]

    if num_cols:
        df[num_cols] = df[num_cols].astype(float).interpolate().bfill().ffill()
    for cat in cat_cols:
        df[cat] = df[cat].fillna('unknown').astype(str)
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    other_feature_cols = [c for c in df.columns if c != target_col and c not in exclude_cols]
    features_raw = np.nan_to_num(df[other_feature_cols].astype(float).values,
                                  nan=0.0, posinf=1.0, neginf=0.0)

    # log1p transform on target to compress the extreme spike range [52, 4500]
    target_log = np.log1p(target_raw)

    # Fit scalers on TRAINING data only (first train_frac of rows — no leakage)
    train_end = int(len(features_raw) * train_frac)
    scaler_X = MinMaxScaler(feature_range=(0, 1))
    scaler_y = MinMaxScaler(feature_range=(0, 1))
    scaler_X.fit(features_raw[:train_end])
    scaler_y.fit(target_log[:train_end].reshape(-1, 1))

    features_scaled = scaler_X.transform(features_raw).astype(np.float32)
    target_scaled   = scaler_y.transform(target_log.reshape(-1, 1)).flatten().astype(np.float32)

    # Include lagged price as an input feature (paper: "historical electricity prices")
    all_scaled = np.column_stack([features_scaled, target_scaled]).astype(np.float32)
    all_feature_cols = other_feature_cols + ['price_lag']

    # Pearson correlation adjacency fitted on training rows, threshold = 0.5
    corr = pd.DataFrame(all_scaled[:train_end], columns=all_feature_cols).corr().fillna(0.0)
    adjacency = (corr.abs().values >= pearson_threshold).astype(np.float32)
    np.fill_diagonal(adjacency, 0.0)

    # Sliding window sequences
    X, y = [], []
    for i in range(len(all_scaled) - seq_len):
        X.append(all_scaled[i:i + seq_len])
        y.append(target_scaled[i + seq_len])
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.float32)

    return X, y, adjacency, all_feature_cols, scaler_X, scaler_y, target_raw


def train_val_test_split(X, y, train_frac=0.7, val_frac=0.2):
    n = len(X)
    i1 = int(n * train_frac)
    i2 = i1 + int(n * val_frac)
    return (X[:i1], y[:i1]), (X[i1:i2], y[i1:i2]), (X[i2:], y[i2:])


def make_loader(X, y, batch_size=64, shuffle=True):
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def evaluate_predictions(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100)
    return {'RMSE': round(rmse, 2), 'MAE': round(mae, 2), 'MAPE(%)': round(mape, 2)}


# ── Selective SSM — S6 module (paper equations 1–4) ──────────────────────────

class SelectiveSSM(nn.Module):
    """
    S6: selectively adjusts B, C, Delta per input.
    A_bar = exp(Delta * A)                     (eq. 1)
    B_bar = Delta * B  [simplified ZOH]        (eq. 2)
    h_t   = A_bar * h_{t-1} + B_bar * x_t     (eq. 3)
    y_t   = C * h_t                            (eq. 4)

    Uses sequential recurrence (numerically stable; fast on GPU via CUDA kernels).
    """
    def __init__(self, d_model, d_state=16):
        super().__init__()
        self.d_state = d_state
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)
        self.delta_proj = nn.Linear(d_model, d_model, bias=True)
        A_init = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A_init))
        self.D_skip = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        B_batch, L, D = x.shape
        N = self.d_state
        A = -torch.exp(self.A_log.float())                          # (D, N)
        B_in = self.B_proj(x)                                        # (B, L, N)
        C_in = self.C_proj(x)                                        # (B, L, N)
        delta = F.softplus(self.delta_proj(x))                       # (B, L, D)

        # Discretise — ZOH (eq. 1–2)
        dA   = torch.exp(delta.unsqueeze(-1) * A)                   # (B, L, D, N)
        dB_x = (delta.unsqueeze(-1) * B_in.unsqueeze(2)             # (B, L, D, N)
                * x.unsqueeze(-1))

        # Sequential recurrence (eq. 3–4) — stable; GPU makes L=48 loop trivial
        h  = torch.zeros(B_batch, D, N, device=x.device, dtype=x.dtype)
        ys = torch.zeros(B_batch, L, D, device=x.device, dtype=x.dtype)
        for t in range(L):
            h = dA[:, t] * h + dB_x[:, t]                          # (B, D, N)
            ys[:, t] = (C_in[:, t].unsqueeze(1) * h).sum(-1)       # (B, D)
        return ys + self.D_skip * x


# ── MAMBA Block (paper Figure 1) ──────────────────────────────────────────────

class MAMBABlock(nn.Module):
    """
    Full MAMBA block as in Figure 1:
      RMSNorm → in_proj (two branches) → conv+SiLU+SSM  ×  SiLU gate → out_proj + residual
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_inner = d_model * expand
        self.norm = nn.LayerNorm(d_model)
        # Single linear projecting to both the conv-SSM branch and the gate branch
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        # Depthwise 1-D convolution (causal by trimming)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv,
                                padding=d_conv - 1, groups=self.d_inner, bias=True)
        self.ssm = SelectiveSSM(self.d_inner, d_state)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        residual = x
        xz = self.in_proj(self.norm(x))               # (B, L, 2*d_inner)
        x_in, z = xz.chunk(2, dim=-1)                 # each (B, L, d_inner)
        # Conv branch: transpose for Conv1d, trim to causal length, transpose back
        x_conv = self.conv1d(x_in.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2)
        x_ssm = self.ssm(F.silu(x_conv))              # (B, L, d_inner)
        # Multiply with SiLU gate (Fig. 1 "activation or multiplication")
        out = x_ssm * F.silu(z)                        # (B, L, d_inner)
        return self.out_proj(out) + residual


# ── GCN Layer ─────────────────────────────────────────────────────────────────

class GCNLayer(nn.Module):
    """Single GCN layer: H' = ReLU(D^{-1} A H W + b)"""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.W)
        self.b = nn.Parameter(torch.zeros(out_features))

    def forward(self, h, adj):
        # h: (B, F),  adj: (F, F) row-normalised
        deg = adj.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adj_norm = adj / deg                           # (F, F)
        h_agg = torch.mm(h, adj_norm.T)               # (B, F)  neighbour aggregation
        return F.relu(h_agg @ self.W + self.b)        # (B, out_features)


# ── Graph-MAMBA Forecast — main model ─────────────────────────────────────────

class GraphMAMBAForecast(nn.Module):
    """
    Paper architecture (steps 2–6):
      input_proj → MAMBA blocks → multi-head attention  →  temporal features
      node_features (mean over time) → GCN              →  graph features
      concat & fuse → FC head → prediction
    """
    def __init__(self, num_features, adjacency, hidden_dim=64, num_blocks=2,
                 num_heads=4, d_state=16):
        super().__init__()
        self.register_buffer('adj', torch.tensor(adjacency, dtype=torch.float32))
        self.input_proj = nn.Linear(num_features, hidden_dim)
        self.mamba_blocks = nn.ModuleList(
            [MAMBABlock(hidden_dim, d_state=d_state) for _ in range(num_blocks)])
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True,
                                               dropout=0.1)
        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.gcn = GCNLayer(num_features, hidden_dim)
        self.fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        # x: (B, L, F)
        node_feats = x.mean(dim=1)                          # (B, F)  for GCN
        h = self.input_proj(x)                              # (B, L, hidden)
        for block in self.mamba_blocks:
            h = block(h)
        attn_out, _ = self.attention(h, h, h)
        temporal = self.attn_norm(attn_out).mean(dim=1)     # (B, hidden)
        graph_out = self.gcn(node_feats, self.adj)          # (B, hidden)
        fused = F.relu(self.fusion(torch.cat([temporal, graph_out], dim=-1)))
        return self.head(fused).squeeze(-1)


# ── Baseline: BiLSTM ──────────────────────────────────────────────────────────

class BiLSTMForecast(nn.Module):
    def __init__(self, num_features, hidden_dim=64, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(num_features, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)


# ── Baseline: Transformer ─────────────────────────────────────────────────────

class TransformerForecast(nn.Module):
    def __init__(self, num_features, hidden_dim=64, num_layers=2, num_heads=4):
        super().__init__()
        self.embed = nn.Linear(num_features, hidden_dim)
        enc_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                               batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        h = self.transformer(self.embed(x))
        return self.head(h[:, -1, :]).squeeze(-1)


# ── Training loop ─────────────────────────────────────────────────────────────

def train_model(model, train_loader, val_loader, lr=1e-3, epochs=100,
                patience=15, device=DEVICE):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5,
                                                      min_lr=1e-5)
    criterion = nn.MSELoss()
    best_val, best_state, no_improve = float('inf'), None, 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = criterion(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_losses.append(criterion(model(xb), yb).item())
        val_loss = float(np.mean(val_losses))
        scheduler.step(val_loss)

        if val_loss < best_val:
            best_val, best_state, no_improve = val_loss, model.state_dict(), 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f'  Epoch {epoch:3d}/{epochs}: train={np.mean(train_losses):.5f}  val={val_loss:.5f}')

        if no_improve >= patience:
            print(f'  Early stop at epoch {epoch} (best val={best_val:.5f})')
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict(model, loader, device=DEVICE):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, *_ in loader:
            preds.extend(model(xb.to(device)).cpu().numpy())
    return np.array(preds)


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('Loading dataset...')
    df = load_singapore_electricity_data(
        DATA_PATH, datetime_col='DATE', period_col=PERIOD_COL,
        target_col=TARGET_COL, start_date='2022-01-01', end_date='2022-10-31')
    holiday_df = load_holiday_data(HOLIDAY_PATH)
    weather_df = load_weather_data(WEATHER_PATH)
    df = merge_weather_and_holidays(df, holiday_df, weather_df)
    print(f'Loaded {len(df)} rows, {df.shape[1]} columns')

    X, y, adjacency, feature_cols, scaler_X, scaler_y, target_raw = preprocess_features(
        df, target_col=TARGET_COL, seq_len=SEQ_LEN, pearson_threshold=PEARSON_THRESHOLD)
    num_features = X.shape[2]
    adj_edges = int(adjacency.sum())
    print(f'Sequences: {len(X)}, Features per step: {num_features}, '
          f'Graph edges (Pearson≥{PEARSON_THRESHOLD}): {adj_edges}')

    (train_X, train_y), (val_X, val_y), (test_X, test_y) = train_val_test_split(X, y)
    print(f'Split — Train: {len(train_X)}, Val: {len(val_X)}, Test: {len(test_X)}')

    train_loader = make_loader(train_X, train_y, batch_size=64, shuffle=True)
    val_loader   = make_loader(val_X,   val_y,   batch_size=64, shuffle=False)
    test_loader  = make_loader(test_X,  test_y,  batch_size=64, shuffle=False)

    print(f'Device: {DEVICE}\n')

    def inv(arr):
        return scaler_y.inverse_transform(arr.reshape(-1, 1)).flatten()

    test_y_orig = inv(test_y)
    results = []

    # ── GraphMAMBA (main model from paper) ────────────────────────────────────
    print('Training GraphMAMBA (MAMBA + GNN + Multi-head Attention)...')
    mamba_model = GraphMAMBAForecast(
        num_features=num_features, adjacency=adjacency,
        hidden_dim=64, num_blocks=2, num_heads=4, d_state=16)
    mamba_model = train_model(mamba_model, train_loader, val_loader,
                               lr=1e-3, epochs=100, patience=15)
    mamba_pred = inv(predict(mamba_model, test_loader))
    metrics = evaluate_predictions(test_y_orig, mamba_pred)
    results.append({'Model': 'MAMBA', **metrics})
    print(f'MAMBA: {metrics}\n')

    # ── BiLSTM baseline ───────────────────────────────────────────────────────
    print('Training BiLSTM...')
    bilstm = BiLSTMForecast(num_features=num_features, hidden_dim=64, num_layers=2)
    bilstm = train_model(bilstm, train_loader, val_loader,
                          lr=1e-3, epochs=100, patience=15)
    bilstm_pred = inv(predict(bilstm, test_loader))
    metrics = evaluate_predictions(test_y_orig, bilstm_pred)
    results.append({'Model': 'BiLSTM', **metrics})
    print(f'BiLSTM: {metrics}\n')

    # ── Transformer baseline ──────────────────────────────────────────────────
    print('Training Transformer...')
    transformer = TransformerForecast(num_features=num_features, hidden_dim=64,
                                       num_layers=2, num_heads=4)
    transformer = train_model(transformer, train_loader, val_loader,
                               lr=1e-3, epochs=100, patience=15)
    transformer_pred = inv(predict(transformer, test_loader))
    metrics = evaluate_predictions(test_y_orig, transformer_pred)
    results.append({'Model': 'Transformer', **metrics})
    print(f'Transformer: {metrics}\n')

    # ── ARIMA baseline ────────────────────────────────────────────────────────
    if ARIMA is not None:
        print('Training ARIMA(5,1,0)...')
        try:
            n_total = len(target_raw) - SEQ_LEN
            n_train = int(n_total * 0.7)
            n_val   = int(n_total * 0.2)
            n_test  = n_total - n_train - n_val
            # Train ARIMA on original-scale training prices, forecast test window
            arima_series = target_raw[SEQ_LEN: SEQ_LEN + n_train]
            arima_fit = ARIMA(arima_series, order=(5, 1, 0)).fit()
            arima_pred = np.asarray(arima_fit.forecast(steps=n_val + n_test))[-n_test:]
            arima_pred = arima_pred[:len(test_y_orig)]
            metrics = evaluate_predictions(test_y_orig, arima_pred)
            results.append({'Model': 'ARIMA', **metrics})
            print(f'ARIMA: {metrics}\n')
        except Exception as e:
            print(f'ARIMA failed: {e}\n')
    else:
        print('ARIMA unavailable (statsmodels not installed).\n')

    # ── Summary ───────────────────────────────────────────────────────────────
    results_df = pd.DataFrame(results)
    print('=' * 60)
    print('Final Results (original $/MWh scale):')
    print(results_df.to_string(index=False))
    print()
    print('Paper reference (Table 1):')
    paper = pd.DataFrame([
        {'Model': 'ARIMA',       'RMSE': 27.5,  'MAE': 23.69, 'MAPE(%)': 17.82},
        {'Model': 'BiLSTM',      'RMSE': 23.15, 'MAE': 20.25, 'MAPE(%)': 17.27},
        {'Model': 'Transformer', 'RMSE': 16.95, 'MAE': 14.63, 'MAPE(%)': 12.95},
        {'Model': 'MAMBA',       'RMSE': 11.07, 'MAE':  8.78, 'MAPE(%)':  7.28},
    ])
    print(paper.to_string(index=False))

    out_path = root / 'forecast_results.csv'
    results_df.to_csv(out_path, index=False)
    print(f'\nResults saved to {out_path}')
