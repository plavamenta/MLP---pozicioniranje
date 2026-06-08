import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import make_scorer
import time
import warnings
warnings.filterwarnings('ignore')

# konstante

RANDOM_SEED = 22
PIXEL       = 0.1    # 1 piksel = 0.1 m
X_MAX       = 150    # granica ose X [m]
Y_MAX       = 70     # granica ose Y [m]
TEST_SIZE   = 0.2    # 80/20 podela
N_STABILITY = 30     # broj iteracija za analizu stabilnosti
K_FOLDS     = 5      # broj foldova za cross-validaciju
AP_COLS     = [f'AP{i}' for i in range(1, 9)]
STD_COLS    = [f'AP{i}_std' for i in range(1, 9)]

np.random.seed(RANDOM_SEED)

# pomocne funkcije

# primenjuje tamnu temu na sve ose
def style_ax(ax):
    ax.set_facecolor('#17191d')
    ax.tick_params(colors='#aaaaaa')
    ax.grid(True, linestyle='--', alpha=0.1, color='#aaaaaa')
    for spine in ax.spines.values():
        spine.set_color('#444444')

# euklidska greska po tacki u metrima
def euclidean_errors(y_true, y_pred):
    return np.sqrt(np.sum((np.array(y_true) - np.array(y_pred)) ** 2, axis=1))

# neophodno za crossval
def rmse_metric(y_true, y_pred):
    return np.sqrt(np.mean(euclidean_errors(y_true, y_pred) ** 2))

rmse_scorer = make_scorer(rmse_metric, greater_is_better=False)

# kreiranje mlp
def make_mlp(arch, activation='relu', seed=RANDOM_SEED, lr=0.0003):
    return MLPRegressor(
        hidden_layer_sizes=arch,
        activation=activation,
        solver='adam', #probala lbfgs
        max_iter=5000,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=100,   
        learning_rate_init=lr,
        learning_rate='adaptive',  # smanjuje lr kad stagnira
        random_state=seed
    )

# kreira, trenira i testira model; vraca rmse u metrima
def fit_eval(arch, Xtr, Xte, yNtr, yte, y_sc, activation='relu', seed=RANDOM_SEED, lr=0.0003): #smanjila lr 
    m = make_mlp(arch, activation, seed, lr)
    m.fit(Xtr, yNtr)
    pred = y_sc.inverse_transform(m.predict(Xte))
    errs = euclidean_errors(yte, pred)
    return np.sqrt(np.mean(errs**2)), m

#stats stampa
def print_stats(label, errors):
    print(f"\n{'-'*50}")
    print(f"  {label}")
    print(f"{'-'*50}")
    print(f"  RMSE   : {np.sqrt(np.mean(errors**2)):.3f} m")
    print(f"  MEAN   : {np.mean(errors):.3f} m")
    print(f"  STD    : {np.std(errors):.3f} m")
    print(f"  MAX    : {np.max(errors):.3f} m")
    print(f"  P(<3m) : {np.mean(errors < 3)*100:.1f}%")
    print(f"  P(<5m) : {np.mean(errors < 5)*100:.1f}%")
    print(f"  P(<10m): {np.mean(errors < 10)*100:.1f}%")

# ucitavanje podataka
df = pd.read_excel(r'RSSI Database (2).xls',
                   header=None).iloc[1:].reset_index(drop=True)
df.columns = AP_COLS + ['X', 'Y']

# pretvaramo tekstualne podatke iz eksel tabele u numericke, u slucaju da program naidje na * pretvorice je u NaN
for col in AP_COLS + ['X', 'Y']:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# min_rssi = df[AP_COLS].min().min()
fill_val = -110 #nedostajuce vrednosti, nesto bolji rezultati za ovu vrednost nego za minimum -10
df[AP_COLS] = df[AP_COLS].fillna(fill_val)

# konverzija koordinata u metre
df['X_m'] = df['X'] * PIXEL
df['Y_m'] = df['Y'] * PIXEL

print(f"Ukupan broj uzoraka : {len(df)}")
print(f"Fill vrednost        : {fill_val:.1f} dBm")


#funkcija koja nam stvara dodatne podatke, ulaz modela
def make_features(data):
    rssi = data[AP_COLS].values.astype(float) # raw RSSI vrednosti
    #stds = data[STD_COLS].values.astype(float) # std po lokaciji po AP-u ; DATA LIKCINA
    rssi_row_std = np.std(rssi, axis=1, keepdims=True)
    fill         = -110
    log_rssi     = np.log1p(rssi - fill) #rssi logovani, log1p ih pomera na pozitivne
    sorted_rssi  = np.sort(rssi, axis=1)[:, ::-1]
    n_visible    = (rssi > -90).sum(axis=1, keepdims=True).astype(float) #broj vidljivih APs
    rssi_max     = rssi.max(axis=1, keepdims=True)  # max rssi
    diff_top2    = (sorted_rssi[:, 0] - sorted_rssi[:, 1])[:, None] #razlika izmedju dva najjaca AP-a

    return np.hstack([
        log_rssi, n_visible, rssi_max, diff_top2, rssi_row_std
    ])

X_all = make_features(df)
y_all = df[['X_m', 'Y_m']].values.astype(float)

print(f"Broj features        : {X_all.shape[1]}")

# podela podataka 80/20, trening/test

df_train, df_test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_SEED)
idx_tr = df_train.index
idx_te = df_test.index

X_tr_raw = X_all[idx_tr]
X_te_raw = X_all[idx_te]
y_tr_raw = y_all[idx_tr]
y_te_raw = y_all[idx_te]

# standardscaler za ulazne podatke, imaju normalnu raspodelu
x_scaler = StandardScaler()
X_tr = x_scaler.fit_transform(X_tr_raw)
X_te = x_scaler.transform(X_te_raw)

# minmaxscaler za izlazne podatke
y_scaler = MinMaxScaler()
yN_tr = y_scaler.fit_transform(y_tr_raw)

y_tr = y_tr_raw
y_te = y_te_raw

print(f"Trening / Test       : {len(X_tr)} / {len(X_te)}")

# vizualna reprezentacija lokacija svih tacaka koje se koriste za ucenje i testiranje

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#2f2f30')
style_ax(ax1); style_ax(ax2)

ax1.scatter(y_tr[:, 0], y_tr[:, 1], c='#d40066', s=15, alpha=0.6, edgecolors='none')
ax1.set_title(f'Trening skup (80%) | n = {len(X_tr)}', color='white', fontsize=14, fontweight='bold', pad=10)
ax1.set_xlabel('X [m]', color='#aaaaaa'); ax1.set_ylabel('Y [m]', color='#aaaaaa')
ax1.invert_yaxis(); ax1.set_xlim(0, X_MAX); ax1.set_ylim(Y_MAX, 0)

ax2.scatter(y_te[:, 0], y_te[:, 1], c='#81eafc', s=15, alpha=0.8, edgecolors='none')
ax2.set_title(f'Test skup (20%) | n = {len(X_te)}', color='white', fontsize=14, fontweight='bold', pad=10)
ax2.set_xlabel('X [m]', color='#aaaaaa'); ax2.set_ylabel('Y [m]', color='#aaaaaa')
ax2.invert_yaxis(); ax2.set_xlim(0, X_MAX); ax2.set_ylim(Y_MAX, 0)

plt.suptitle('Prikaz lokacija merenja', color='white', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('mlp_fig1_lokacije.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig1_lokacije.png")

# uticaj broja neurona u jednom skrivenom sloju

neuron_counts = [4, 8, 16, 32, 64, 128, 256]
rmse_1layer   = []

# pravimo privremenu podelu trening seta na sub-trening i validaciju, inace imamo data leak
X_sub_tr, X_val_tmp, yN_sub_tr, yN_val_tmp = train_test_split(
    X_tr, yN_tr, test_size=0.2, random_state=RANDOM_SEED
)

# za evaluaciju nam treba y_val u metrima
y_val_tmp_meters = y_scaler.inverse_transform(yN_val_tmp)

print("\nIspitivanje broja neurona u jednom skrivenom sloju...")
for n in neuron_counts:
    rmse, _ = fit_eval((n,), X_sub_tr, X_val_tmp, yN_sub_tr, y_val_tmp_meters, y_scaler)
    rmse_1layer.append(rmse)
    print(f"  n={n:4d}  ->  RMSE = {rmse:.3f} m")

best_n = neuron_counts[np.argmin(rmse_1layer)]
print(f"\n  Optimalan broj neurona u jednom sloju: {best_n}")

# poredjenje arhitektura; odabir arhitekture

architectures = {
    '1x64'         : (64,),
    '1x256'        : (256,),
    '2x128'        : (128, 128),
    '3x64'         : (64, 64, 64),
    '3x128'        : (128, 128, 64),
    '4x(400-50)'   : (400, 200, 100, 50),
    '4x(512-64)'   : (512, 256, 128, 64),
    '4x(512-128)'  : (512, 512, 256, 128),  #naravno da POSLEDNJE 2 najbolji rezultat
}
rmse_arch = {}

print("\nPoredjenje arhitektura (cross-validacija)...")
for label, arch in architectures.items():
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', make_mlp(arch))
    ])
    cv_scores = cross_val_score(pipeline, X_tr_raw, y_tr_raw,
                                cv=KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED),
                                scoring=rmse_scorer)
    rmse = -np.mean(cv_scores)
    rmse_arch[label] = rmse
    print(f"  {label:15s}  ->  CV RMSE = {rmse:.3f} m")

best_arch_label = min(rmse_arch, key=rmse_arch.get)
best_arch       = architectures[best_arch_label]
print(f"\n  Optimalna arhitektura: {best_arch_label} -> {best_arch}")

# crtanje grafika uticaja neurona u jednom sloju, kao i grafika performansi u zavisnosti od arhitekture

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.patch.set_facecolor('#2f2f30')
style_ax(axes[0]); style_ax(axes[1])

axes[0].plot(neuron_counts, rmse_1layer, color='#81eafc', linewidth=2.5, marker='o', markersize=7)
axes[0].axvline(best_n, color='#ff6b6b', linestyle='--', linewidth=1.5, label=f'Optimum n={best_n}')
axes[0].scatter([best_n], [min(rmse_1layer)], color='#ff6b6b', s=120, zorder=5)
axes[0].annotate(
    f'Min RMSE = {min(rmse_1layer):.2f} m\nn = {best_n}',
    xy=(best_n, min(rmse_1layer)),
    xytext=(best_n + 30, min(rmse_1layer) + 0.5),
    color='white', fontsize=9, fontweight='bold',
    bbox=dict(facecolor='#17191d', edgecolor='#ff6b6b', boxstyle='round,pad=0.4', alpha=0.9),
    arrowprops=dict(arrowstyle='->', color='#ff6b6b')
)
axes[0].set_xlabel('Broj neurona u skrivenom sloju', color='#aaaaaa', fontsize=11)
axes[0].set_ylabel('RMSE [m]', color='#aaaaaa', fontsize=11)
axes[0].set_title('Uticaj broja neurona (1 skriveni sloj)', color='white', fontsize=13, fontweight='bold')
axes[0].legend(facecolor='#17191d', labelcolor='white')

colors_bar = ['#ff6b6b' if k == best_arch_label else '#81eafc' for k in rmse_arch]
bars = axes[1].bar(list(rmse_arch.keys()), list(rmse_arch.values()), color=colors_bar, edgecolor='#17191d')
for bar, val in zip(bars, rmse_arch.values()):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{val:.2f}', ha='center', va='bottom', color='white', fontsize=9)
axes[1].set_xlabel('Arhitektura mreze', color='#aaaaaa', fontsize=11)
axes[1].set_ylabel('RMSE [m]', color='#aaaaaa', fontsize=11)
axes[1].set_title('Poredjenje arhitektura MLP mreze', color='white', fontsize=13, fontweight='bold')
axes[1].tick_params(axis='x', colors='#aaaaaa', labelsize=8, rotation=20)
axes[1].legend(handles=[mpatches.Patch(color='#ff6b6b', label=f'Optimalna: {best_arch_label}')],
               facecolor='#17191d', labelcolor='white')

plt.tight_layout()
plt.savefig('mlp_fig2_arhitekture.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig2_arhitekture.png")

# testiranje razlicitih aktivacionih funkcija, koristim arhitekturu koja je pobedila prethodno
# vde biramo najbolju aktivacionu funkciju

activations = ['relu', 'tanh', 'logistic']
act_labels  = ['ReLU', 'Tanh', 'Logistic']
act_colors  = ['#81eafc', '#ff6b6b', '#ffa500']
rmse_act    = []
time_act    = []

print("\nAnaliza funkcija aktivacije...")
for act in activations:
    t0 = time.time()
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', make_mlp(best_arch, activation=act))
    ])
    cv_scores = cross_val_score(pipeline, X_tr_raw, y_tr_raw,
                                cv=KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_SEED),
                                scoring=rmse_scorer)
    rmse    = -np.mean(cv_scores)
    elapsed = time.time() - t0
    rmse_act.append(rmse)
    time_act.append(elapsed)
    print(f"  {act:10s}  ->  CV RMSE = {rmse:.3f} m  |  vreme = {elapsed:.2f} s")

best_act = activations[np.argmin(rmse_act)]
print(f"\n  Optimalna aktivaciona funkcija: {best_act}")

# odredjivanje zavisnosti vremena treniranja od broja neurona u mrezi 

arch_timing = {
    '1x64'        : (64,),
    '1x256'       : (256,),
    '2x128'       : (128, 128),
    '3x64'        : (64, 64, 64),
    '4x(400-50)'  : (400, 200, 100, 50),
    '4x(512-128)' : (512, 512, 256, 128),
}
timing_rmse  = []
timing_times = []
timing_sizes = []

print("\nAnaliza vremena treniranja...")
for label, arch in arch_timing.items():
    t0 = time.time()
    rmse, _ = fit_eval(arch, X_tr, X_te, yN_tr, y_te, y_scaler, activation=best_act)
    elapsed = time.time() - t0
    timing_rmse.append(rmse)
    timing_times.append(elapsed)
    timing_sizes.append(sum(arch))
    print(f"  {label:15s}  ->  RMSE = {rmse:.3f} m  |  vreme = {elapsed:.2f} s")

fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.patch.set_facecolor('#2f2f30')
style_ax(axes[0]); style_ax(axes[1])

# crtanje grafika zavisnost vremena treniranaj od broja neurona u arhitekturi
sc = axes[0].scatter(timing_sizes, timing_times, c=timing_times, cmap='plasma',
                     s=150, zorder=5, edgecolors='white', linewidths=0.5)
for i, label in enumerate(arch_timing.keys()):
    axes[0].annotate(label, (timing_sizes[i], timing_times[i]),
                     textcoords='offset points', xytext=(8, 4), color='white', fontsize=9)
axes[0].plot(timing_sizes, timing_times, color='#81eafc', linewidth=1.5, linestyle='--', alpha=0.5)
cbar = plt.colorbar(sc, ax=axes[0])
cbar.set_label('Vreme [s]', color='white')
cbar.ax.yaxis.set_tick_params(color='white', labelcolor='white')
axes[0].set_xlabel('Ukupan broj neurona', color='#aaaaaa', fontsize=12)
axes[0].set_ylabel('Vreme treniranja [s]', color='#aaaaaa', fontsize=12)
axes[0].set_title('Zavisnost vremena treniranja od velicine mreze', color='white', fontsize=13, fontweight='bold')

# crtanje uticaja aktivacione funkcije na rmse, za najbolju arhitekturu!!
best_act_colors = ['#ff6b6b' if a == best_act else c for a, c in zip(activations, act_colors)]
bars = axes[1].bar(act_labels, rmse_act, color=best_act_colors, edgecolor='#17191d')
for bar, val in zip(bars, rmse_act):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                 f'{val:.2f} m', ha='center', va='bottom', color='white', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Funkcija aktivacije', color='#aaaaaa', fontsize=12)
axes[1].set_ylabel('RMSE [m]', color='#aaaaaa', fontsize=12)
axes[1].set_title('Uticaj aktivacione funkcije na RMSE', color='white', fontsize=13, fontweight='bold')
axes[1].legend(handles=[mpatches.Patch(color='#ff6b6b', label=f'Optimalna: {best_act}')],
               facecolor='#17191d', labelcolor='white')

plt.tight_layout()
plt.savefig('mlp_fig3_aktivacija_vreme.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig3_aktivacija_vreme.png")

# testiranja stabilnosti modela za 30 razlicitih podela

print(f"\nAnaliza stabilnosti ({N_STABILITY} pokretanja)...")
rmse_stability = []

for seed in range(N_STABILITY):
    df_tr_s, df_te_s = train_test_split(df, test_size=TEST_SIZE, random_state=seed)
    idx_tr_s = df_tr_s.index
    idx_te_s = df_te_s.index

    xs = StandardScaler()
    xtr_s = xs.fit_transform(X_all[idx_tr_s])
    xte_s = xs.transform(X_all[idx_te_s])

    ys = MinMaxScaler()
    yntr_s  = ys.fit_transform(y_all[idx_tr_s])
    yte_raw = y_all[idx_te_s]

    r, _ = fit_eval(best_arch, xtr_s, xte_s, yntr_s, yte_raw, ys,
                    activation=best_act, seed=seed)
    rmse_stability.append(r)

print(f"  Stabilnost: mu={np.mean(rmse_stability):.3f} m, sigma={np.std(rmse_stability):.3f} m")

# crtanje grafika stabilnosti 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor('#2f2f30')
for ax in axes: style_ax(ax)

axes[0].plot(range(1, N_STABILITY+1), rmse_stability, color='#81eafc', linewidth=2, marker='o', markersize=4)
axes[0].axhline(np.mean(rmse_stability), color='#ff6b6b', linestyle='--', linewidth=1.5,
                label=f'Prosek = {np.mean(rmse_stability):.2f} m')
axes[0].fill_between(range(1, N_STABILITY+1),
    np.mean(rmse_stability) - np.std(rmse_stability),
    np.mean(rmse_stability) + np.std(rmse_stability),
    alpha=0.15, color='#ff6b6b', label=f'+-1 sigma = {np.std(rmse_stability):.2f} m')
axes[0].set_xlabel('Iteracija', color='#aaaaaa')
axes[0].set_ylabel('RMSE [m]', color='#aaaaaa')
axes[0].set_title(f'Stabilnost MLP modela za {N_STABILITY} pokretanja', color='white', fontsize=13, fontweight='bold')
axes[0].legend(facecolor='#2a2a4e', labelcolor='white')

axes[1].hist(rmse_stability, bins=10, color='#81eafc', edgecolor='#17191d', alpha=0.85)
axes[1].axvline(np.mean(rmse_stability), color='#ff6b6b', linestyle='--', linewidth=2,
                label=f'mu={np.mean(rmse_stability):.2f}, sigma={np.std(rmse_stability):.2f}')
axes[1].set_xlabel('RMSE [m]', color='#aaaaaa')
axes[1].set_ylabel('Ucestalost', color='#aaaaaa')
axes[1].set_title('Raspodela RMSE greske', color='white', fontsize=13, fontweight='bold')
axes[1].legend(facecolor='#2a2a4e', labelcolor='white')

plt.tight_layout()
plt.savefig('mlp_fig4_stabilnost.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig4_stabilnost.png")

# segmentacija prostora; 6 segmenata:  3 po x, 2 po y

N_SEGMENTS = 6
X_BREAKS   = [0, 50, 100, 150]
Y_BREAKS   = [0, 35, 70]
SEG_COLORS = ['#81eafc', '#ff6b6b', '#ffa500', '#a8ff78', '#bc92ff', '#fdec6d']
SEG_LABELS = [f'Segment {i}' for i in range(N_SEGMENTS)]

def assign_segment(row):
    x, y = row['X_m'], row['Y_m']
    
    # ove petlje namerno ovakve jer ostavljaju prostor da povecamo broj segemata

    # odredjujemo x indekse: 0, 1, 2 
    ix = 0
    for i in range(len(X_BREAKS) - 1):
        if x < X_BREAKS[i + 1]:
            ix = i
            break
    # odredjujemo y indekse: 0, 1
    iy = 1 if y >= Y_BREAKS[1] else 0
    # id segmenta, od 0 do 5
    return ix + (iy * 3)

df_train = df_train.copy()
df_test  = df_test.copy()

df_train['seg'] = df_train.apply(assign_segment, axis=1)
df_test['seg']  = df_test.apply(assign_segment, axis=1)

# globalni mlp, jedan model za ceo prostor

print(f"\nFinalni globalni MLP ({best_arch_label}, {best_act})...")
rmse_final, mlp_final = fit_eval(best_arch, X_tr, X_te, yN_tr, y_te, y_scaler, activation=best_act)
y_pred_final = y_scaler.inverse_transform(mlp_final.predict(X_te))
errors_final = euclidean_errors(y_te, y_pred_final)
print(f"  Globalni RMSE = {rmse_final:.3f} m  (iters={mlp_final.n_iter_})")

# segmentisani mlp model

# svaki segment ima sopstveni StandardScaler i MinMaxScaler, jer razlicite zone imaju razlicite RSSI distribucije
# model treniran samo na podacima iz tog segmenta 

y_pred_seg = y_pred_final.copy()
seg_models = {}

print("\nSegmentacija prostora na osnovu trening seta:")
for s in range(N_SEGMENTS):
    print(f"  {SEG_LABELS[s]}: {np.sum(df_train['seg'] == s)} uzoraka")

print("\nTreniranje segmentisanih MLP modela...")
for s in range(N_SEGMENTS):
    mtr = (df_train['seg'] == s).values
    mte = (df_test['seg']  == s).values

    if mtr.sum() < 10 or mte.sum() == 0:
        continue

    # sopstveni scaleri po segmentu
    xs_seg = StandardScaler()
    ys_seg = MinMaxScaler()
    Xtr_seg  = xs_seg.fit_transform(X_tr_raw[mtr])
    Xte_seg  = xs_seg.transform(X_te_raw[mte])
    yNtr_seg = ys_seg.fit_transform(y_tr_raw[mtr])

    rmse_s, model_s = fit_eval(best_arch, Xtr_seg, Xte_seg,
                                yNtr_seg, y_te[mte], ys_seg, activation=best_act)
    seg_models[s] = (model_s, xs_seg, ys_seg)
    y_pred_seg[mte] = ys_seg.inverse_transform(model_s.predict(Xte_seg))
    print(f"  Segment {s}: RMSE = {rmse_s:.3f} m")

errors_seg = euclidean_errors(y_te, y_pred_seg)

# statistike

print_stats(f"Globalni model ({best_arch_label})", errors_final)
print_stats(f"Segmentisani model", errors_seg)

rmse_glob = np.sqrt(np.mean(errors_final**2))
rmse_seg  = np.sqrt(np.mean(errors_seg**2))
poboljsanje = (rmse_glob - rmse_seg) / rmse_glob * 100
print(f"\nUkupno poboljsanje segmentacijom: {poboljsanje:.2f}%")

# grafik segmentacije prostora

seg_plot = df.apply(assign_segment, axis=1).values
X_plot = df['X_m'].values
Y_plot = df['Y_m'].values

fig, ax = plt.subplots(figsize=(13, 6))
fig.patch.set_facecolor('#1a1a2e')
style_ax(ax)

# crtanje svake zone posebnom bojom
for s in range(N_SEGMENTS):
    mask = (seg_plot == s)
    ax.scatter(X_plot[mask], Y_plot[mask],
               c=SEG_COLORS[s], s=25, alpha=0.9,
               label=f'Segment {s}', edgecolors='none', zorder=2)

# crtanje granica zona
for xb in X_BREAKS[1:-1]:
    ax.axvline(xb, color='white', linestyle=':', linewidth=2, alpha=0.9, zorder=3)
ax.axhline(35, color='white', linestyle='--', linewidth=2, alpha=0.9, zorder=3)

for i, text in enumerate(['Seg 0', 'Seg 1', 'Seg 2', 'Seg 3', 'Seg 4', 'Seg 5']):
    # priblizne koordinate za tekst u sredini svakog segmenta
    tx = (X_BREAKS[i % 3] + X_BREAKS[(i % 3) + 1]) / 2
    ty = 17 if i < 3 else 52
    ax.text(tx, ty, text, color='white', fontsize=12, ha='center', alpha=0.4, fontweight='bold')

ax.set_title(f'Segmentacija prostora na {N_SEGMENTS} zona', color='white', fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('X [m]', color='#aaaaaa'); ax.set_ylabel('Y [m]', color='#aaaaaa')
ax.invert_yaxis(); ax.set_xlim(0, X_MAX); ax.set_ylim(Y_MAX, 0)
ax.legend(facecolor='#17191d', labelcolor='white', loc='upper right', framealpha=1, edgecolor='#444444')

plt.tight_layout()
plt.savefig('mlp_fig5_segmentacija.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig5_segmentacija.png")

# histogram greske

def draw_histogram(ax, errors, title, color):
    rmse_v = np.sqrt(np.mean(errors**2))
    mean_v = np.mean(errors)
    std_v  = np.std(errors)
    ax.hist(errors, bins=30, color=color, edgecolor='#17191d', alpha=0.8)
    ax.axvline(mean_v, color='#ff6b6b', linestyle='--', linewidth=2.5, label=f'Mean = {mean_v:.2f} m')
    ax.axvline(mean_v + std_v, color='#ffa500', linestyle=':', linewidth=1.5, label=f'+-1 sigma = {std_v:.2f} m')
    ax.axvline(max(0, mean_v - std_v), color='#ffa500', linestyle=':', linewidth=1.5)
    info = (f'=== STATISTIKA ===\n'
            f'RMSE  : {rmse_v:.2f} m\n'
            f'MEAN  : {mean_v:.2f} m\n'
            f'STD   : {std_v:.2f} m\n'
            f'MAX   : {np.max(errors):.2f} m\n'
            f'P(<3m): {np.mean(errors < 3)*100:.1f}%\n'
            f'P(<5m): {np.mean(errors < 5)*100:.1f}%\n'
            f'P(<10m): {np.mean(errors < 10)*100:.1f}%')
    ax.text(0.97, 0.97, info, transform=ax.transAxes, color='white', fontsize=9,
            va='top', ha='right', fontfamily='monospace',
            bbox=dict(facecolor='#2a2a4e', alpha=0.9, edgecolor='#ff6b6b', boxstyle='round,pad=0.8'))
    ax.set_xlabel('Greska pozicioniranja [m]', color='#aaaaaa', fontsize=11)
    ax.set_ylabel('Broj uzoraka', color='#aaaaaa', fontsize=11)
    ax.set_title(title, color='white', fontsize=12, fontweight='bold', pad=12)
    ax.legend(facecolor='#2f2f30', labelcolor='white', fontsize=9)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#2f2f30')
for ax in axes: style_ax(ax)

draw_histogram(axes[0], errors_final, f'Globalni MLP  ({best_arch_label}, {best_act})', '#81eafc')
draw_histogram(axes[1], errors_seg,   f'Segmentisani MLP  ({N_SEGMENTS} zone, {best_arch_label}, {best_act})', '#a8ff78')

plt.suptitle('Finalna analiza preciznosti MLP modela', color='white', fontsize=15, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('mlp_fig6_finalna_analiza.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig6_finalna_analiza.png")

# prostorna mapa greske 

vmax = max(errors_final.max(), errors_seg.max())

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.patch.set_facecolor('#2f2f30')
for ax in axes: style_ax(ax)

sc1 = axes[0].scatter(y_te[:, 0], y_te[:, 1], c=errors_final, cmap='plasma',
                      s=45, edgecolors='white', linewidths=0.2, vmin=0, vmax=vmax)
axes[0].set_title('Globalni MLP - prostorni raspored greske', color='white', fontsize=12, fontweight='bold')
cb1 = plt.colorbar(sc1, ax=axes[0]); cb1.set_label('Greska [m]', color='white')
cb1.ax.yaxis.set_tick_params(color='white', labelcolor='white')
axes[0].set_xlabel('X [m]', color='#aaaaaa'); axes[0].set_ylabel('Y [m]', color='#aaaaaa')
axes[0].invert_yaxis(); axes[0].set_xlim(0, X_MAX); axes[0].set_ylim(Y_MAX, 0)

sc2 = axes[1].scatter(y_te[:, 0], y_te[:, 1], c=errors_seg, cmap='plasma',
                      s=45, edgecolors='white', linewidths=0.2, vmin=0, vmax=vmax)
for xb in X_BREAKS[1:-1]:
    axes[1].axvline(xb, color='white', linestyle=':', linewidth=1.2, alpha=0.6)
axes[1].axhline(35, color='white', linestyle='--', linewidth=1.2, alpha=0.5)
axes[1].set_title('Segmentisani MLP - prostorni raspored greske', color='white', fontsize=12, fontweight='bold')
cb2 = plt.colorbar(sc2, ax=axes[1]); cb2.set_label('Greska [m]', color='white')
cb2.ax.yaxis.set_tick_params(color='white', labelcolor='white')
axes[1].set_xlabel('X [m]', color='#aaaaaa'); axes[1].set_ylabel('Y [m]', color='#aaaaaa')
axes[1].invert_yaxis(); axes[1].set_xlim(0, X_MAX); axes[1].set_ylim(Y_MAX, 0)

plt.suptitle('Prostorni raspored greske pozicioniranja', color='white', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('mlp_fig7_mapa_greske.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig7_mapa_greske.png")

# poredjenje metrika

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor('#2f2f30')
style_ax(ax)

metrics_names = ['RMSE', 'MEAN', 'STD']
vals_g = [np.sqrt(np.mean(errors_final**2)), np.mean(errors_final), np.std(errors_final)]
vals_s = [np.sqrt(np.mean(errors_seg**2)),   np.mean(errors_seg),   np.std(errors_seg)]

x = np.arange(len(metrics_names)); w = 0.35
b1 = ax.bar(x - w/2, vals_g, w, label='Globalni MLP',     color='#81eafc', edgecolor='#17191d')
b2 = ax.bar(x + w/2, vals_s, w, label='Segmentisani MLP', color='#a8ff78', edgecolor='#17191d')
for bar in list(b1) + list(b2):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
            f'{bar.get_height():.2f}', ha='center', va='bottom', color='white', fontsize=10)
ax.set_xticks(x); ax.set_xticklabels(metrics_names, color='#aaaaaa', fontsize=13)
ax.set_ylabel('Greska [m]', color='#aaaaaa', fontsize=12)
ax.set_title('Globalni vs Segmentisani MLP - poredjenje metrika', color='white', fontsize=14, fontweight='bold')
ax.legend(facecolor='#17191d', labelcolor='white', fontsize=11)

plt.tight_layout()
plt.savefig('mlp_fig8_poredjenje.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
plt.close()
print("Sacuvano: mlp_fig8_poredjenje.png")

# rezime svega

rg     = np.sqrt(np.mean(errors_final**2))
rs     = np.sqrt(np.mean(errors_seg**2))
pobolj = (rg - rs) / rg * 100

print(f"""
{'='*60}
  Finalni rezime
{'='*60}

  Optimalna arhitektura : {best_arch_label}  {best_arch}
  Aktivaciona funkcija  : {best_act}
  Normalizacija ulaza   : StandardScaler (z-score)
  Normalizacija izlaza  : MinMaxScaler [0,1]
  Solver                : Adam | Adaptive LR | Early stopping
  Features              : {X_all.shape[1]} (RSSI logovano + vidljivih AP-ova + max RSII + razlika izmedju najjacih AP + std AP-ova jednog uzorka)

  Globalni MLP:
    RMSE  = {rg:.3f} m
    MEAN  = {np.mean(errors_final):.3f} m
    STD   = {np.std(errors_final):.3f} m

  Segmentisani MLP ({N_SEGMENTS} zona):
    RMSE  = {rs:.3f} m
    MEAN  = {np.mean(errors_seg):.3f} m
    STD   = {np.std(errors_seg):.3f} m
    Poboljsanje RMSE: {pobolj:.1f}%

  Stabilnost ({N_STABILITY} podela):
    mu    = {np.mean(rmse_stability):.3f} m
    sigma = {np.std(rmse_stability):.3f} m

{'='*60}
""")