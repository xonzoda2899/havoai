"""HavoAI core: features, own models (PyTorch), training loop, inference. Written by the team."""
import json
import numpy as np, pandas as pd
import torch, torch.nn as nn

WEATHER = ['temp_mean','temp_min','temp_max','humidity_mean','pressure_mean','wind_speed_mean',
           'wind_dir_sin','wind_dir_cos','precip_sum','blh_mean']
NEXT_W = ['temp_mean','wind_speed_mean','blh_mean','precip_sum','humidity_mean','pressure_mean']
SENSORS = ['pm10','no2','so2','co','s5p_no2_mean','s5p_aer_ai_mean']   # >70% missing -> ablation only
GROUPS = {
 'lags': ['lp0','lp1','lp2','lp3','lp7','roll3','roll7','d1'],
 'weather_today': WEATHER + ['temp_range','dpress','dtemp','dry_days'],
 'weather_next': ['n_'+c for c in NEXT_W] + ['n_dtemp','n_dpress'],
 'calendar': ['doy_sin','doy_cos','is_weekend','heating'],
}
ALL_FEATS = [c for g in GROUPS.values() for c in g]
SEQ_COLS = ['lp0'] + WEATHER + ['n_temp_mean','n_wind_speed_mean','n_blh_mean','n_precip_sum'] + ['doy_sin','doy_cos','heating']

def clean_pm(df):
    d = df.copy(); d['date'] = pd.to_datetime(d['date'])
    d = d.sort_values('date').drop_duplicates('date').set_index('date').asfreq('D')
    pm = (d['pm25_filled'] if 'pm25_filled' in d else d['pm25']).astype(float).copy()
    if 'pm25_flag' in d:
        pm[d['pm25_flag'].isin(['check_high', 'check_low'])] = np.nan   # impossible/suspicious spikes
    pm = pm.interpolate(limit=2, limit_area='inside')                   # fill only short gaps
    return d, pm

def build_features(df):
    d, pm = clean_pm(df)
    F = pd.DataFrame(index=d.index)
    lp = np.log1p(pm)
    F['pm_today'] = pm; F['lp0'] = lp
    for k in (1, 2, 3, 7): F[f'lp{k}'] = lp.shift(k)
    F['roll3'] = lp.rolling(3, min_periods=2).mean()
    F['roll7'] = lp.rolling(7, min_periods=3).mean()
    F['lp3'] = F['lp3'].fillna(F['roll3']); F['lp7'] = F['lp7'].fillna(F['roll7'])
    F['d1'] = lp - lp.shift(1)
    for c in WEATHER: F[c] = d[c]
    F['temp_range'] = d['temp_max'] - d['temp_min']
    F['dpress'] = d['pressure_mean'].diff(); F['dtemp'] = d['temp_mean'].diff()
    rain = d['precip_sum'] > 0.5
    F['dry_days'] = (~rain).groupby(rain.cumsum()).cumsum().clip(upper=30)
    for c in NEXT_W: F['n_'+c] = d[c].shift(-1)              # tomorrow's weather (forecast in the app)
    F['n_dtemp'] = F['n_temp_mean'] - d['temp_mean']; F['n_dpress'] = F['n_pressure_mean'] - d['pressure_mean']
    doy = d.index.dayofyear.values
    F['doy_sin'] = np.sin(2*np.pi*doy/365.25); F['doy_cos'] = np.cos(2*np.pi*doy/365.25)
    F['is_weekend'] = (d.index.dayofweek >= 5).astype(int)
    F['heating'] = d.index.month.isin([11, 12, 1, 2, 3]).astype(int)
    for c in SENSORS:
        if c in d: F[c] = d[c]
    F['target'] = pm.shift(-1)
    F['y'] = np.log1p(F['target']) - lp                          # next-day change in log space
    return F

def make_windows(F, cols, L=7):
    A = F[cols].to_numpy(dtype=float)
    cs = np.concatenate([[0], np.cumsum(np.isnan(A).any(1).astype(int))])
    idx = [i for i in range(L-1, len(A)) if cs[i+1] - cs[i+1-L] == 0]
    X = np.stack([A[i-L+1:i+1] for i in idx]) if idx else np.empty((0, L, len(cols)))
    return X, F.index[idx]

def aqi_category(v):
    for lim, name in [(50,'Good'),(100,'Moderate'),(150,'Unhealthy for sensitive groups'),
                      (200,'Unhealthy'),(300,'Very unhealthy')]:
        if v <= lim: return name
    return 'Hazardous'

# ---------------- own models ----------------
class ResBlock(nn.Module):
    def __init__(s, d, p):
        super().__init__()
        s.f = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d))
    def forward(s, x): return x + s.f(x)

class MLP(nn.Module):
    def __init__(s, n_in, h=64, n_blocks=2, p=0.1, n_out=1):
        super().__init__()
        s.inp = nn.Linear(n_in, h); s.blocks = nn.Sequential(*[ResBlock(h, p) for _ in range(n_blocks)])
        s.head = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, n_out)); s.n_out = n_out
    def forward(s, x):
        o = s.head(s.blocks(s.inp(x)))
        return o.squeeze(-1) if s.n_out == 1 else o

class GRUNet(nn.Module):
    def __init__(s, n_in, h=64, layers=1, p=0.1):
        super().__init__()
        s.gru = nn.GRU(n_in, h, layers, batch_first=True, dropout=p if layers > 1 else 0.0)
        s.head = nn.Sequential(nn.Dropout(p), nn.Linear(h, 1))
    def forward(s, x):
        o, _ = s.gru(x); return s.head(o[:, -1]).squeeze(-1)

def build_from_cfg(name, cfg, n_in):
    if name == 'mlp': return MLP(n_in, cfg['h'], cfg['blocks'], cfg['p'])
    return GRUNet(n_in, cfg['h'], cfg['layers'], cfg['p'])

def fit_torch(model, Xtr, ytr, Xva=None, yva=None, epochs=250, lr=2e-3, wd=1e-3, bs=64,
              patience=30, seed=0, dev='cpu', fixed_epochs=None, lossf=None, cls=False):
    torch.manual_seed(seed); np.random.seed(seed)
    model = model.to(dev); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    lossf = lossf or nn.HuberLoss(delta=0.3)
    ydt = torch.long if cls else torch.float32
    Xt = torch.tensor(Xtr, dtype=torch.float32, device=dev); yt = torch.tensor(ytr, dtype=ydt, device=dev)
    use_val = Xva is not None and fixed_epochs is None
    if use_val:
        Xv = torch.tensor(Xva, dtype=torch.float32, device=dev); yv = torch.tensor(yva, dtype=ydt, device=dev)
    E = fixed_epochs or epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
    n = len(Xt); best_loss, best_state, best_ep, bad = 1e9, None, E, 0
    for ep in range(1, E+1):
        model.train(); perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i+bs]; opt.zero_grad(); lossf(model(Xt[b]), yt[b]).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if use_val:
            model.eval()
            with torch.no_grad(): vl = lossf(model(Xv), yv).item()
            if vl < best_loss - 1e-5:
                best_loss, best_ep, bad = vl, ep, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= patience: break
    if use_val and best_state is not None: model.load_state_dict(best_state)
    return model, best_ep

def predict_torch(model, X, dev='cpu'):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32, device=dev)).cpu().numpy()

# ---------------- inference for the app ----------------
def predict_next(df_recent, models_dir='models', name=None):
    """df_recent: >=30 recent daily rows in the dataset format, PLUS one extra row for tomorrow that holds
    the weather forecast (pm25 empty). Returns tomorrow's PM2.5 (AQI units) and category."""
    import joblib
    if name is None: name = json.load(open(f'{models_dir}/best.json'))['name']
    F = build_features(df_recent); t = F.index[F['lp0'].notna()][-1]
    if name in ('ridge', 'hgb'):
        a = joblib.load(f'{models_dir}/{name}.joblib'); X = F.loc[[t], a['features']]
        if X.isna().any().any() and name == 'ridge': raise ValueError('Missing input values: ' + ', '.join(X.columns[X.isna().any()]))
        if a['scaler'] is not None: X = a['scaler'].transform(X)
        delta = float(a['model'].predict(X)[0])
    else:
        a = torch.load(f'{models_dir}/{name}.pt', map_location='cpu', weights_only=False)
        if name == 'mlp': X = F.loc[[t], a['features']].to_numpy(float)
        else: X = F.loc[:t].tail(a['L'])[a['cols']].to_numpy(float)[None]
        if np.isnan(X).any() or X.shape[-2 if name == 'gru' else 0] < 1: raise ValueError('Missing input values (need complete recent days and tomorrow forecast).')
        X = (X - a['mean']) / a['std']
        ds = []
        for st in a['states']:
            m = build_from_cfg(name, a['cfg'], a['n_in']); m.load_state_dict(st)
            ds.append(float(predict_torch(m, X.astype(np.float32))[0]))
        delta = float(np.mean(ds))
    pred = float(np.expm1(F.loc[t, 'lp0'] + delta))
    return {'forecast_for': str((t + pd.Timedelta(days=1)).date()), 'pm25_aqi': round(pred, 1),
            'category': aqi_category(pred), 'model': name}


def predict_cause(df_recent, models_dir='models'):
    """Likely driver of tomorrow's PM2.5 (PROXY label from physical rules, not a measured cause). Same input as predict_next."""
    import joblib
    meta = json.load(open(f'{models_dir}/best_cause.json'))
    F = build_features(df_recent); t = F.index[F['lp0'].notna()][-1]; x = F.loc[[t], ALL_FEATS]
    if meta['name'] == 'hgb':
        a = joblib.load(f'{models_dir}/cause_hgb.joblib'); proba = a['model'].predict_proba(x)[0]
        classes = [a['classes'][i] for i in a['model'].classes_]
    else:
        a = torch.load(f'{models_dir}/cause_mlp.pt', map_location='cpu', weights_only=False)
        if x.isna().any().any(): raise ValueError('Missing input values.')
        net = MLP(len(ALL_FEATS), 64, 2, 0.2, n_out=len(a['classes'])); net.load_state_dict(a['state'])
        z = predict_torch(net, ((x.to_numpy(float) - a['mean']) / a['std']).astype(np.float32))[0]
        proba = np.exp(z - z.max()); proba /= proba.sum(); classes = a['classes']
    k = int(np.argmax(proba))
    return {'forecast_for': str((t + pd.Timedelta(days=1)).date()), 'cause': classes[k], 'probability': round(float(proba[k]), 2), 'proxy_label': True}
