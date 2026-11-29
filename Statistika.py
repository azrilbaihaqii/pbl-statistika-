import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.diagnostic import linear_reset, het_breuschpagan, acorr_breusch_godfrey
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy.stats import shapiro
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error
import matplotlib.pyplot as plt

# 1. BACA DATA DARI CSV
df = pd.read_csv('DataStat.csv')

print("=== 0. SEBARAN RESPONDEN PER PROGRAM STUDI ===")
print(df.iloc[:, 1].value_counts())

# Ambil kolom indeks 2, 3, 4, 5 (X1, X2, X3, Y)
df_vars = df.iloc[:, 2:6].copy()
df_vars.columns = ['X1', 'X2', 'X3', 'Y']

# Konversi skala Likert teks ke angka (1 - 5)
skala = {
    'sangat tidak setuju': 1,
    'tidak setuju': 2,
    'netral': 3,
    'setuju': 4,
    'sangat setuju': 5
}

for col in df_vars.columns:
    df_vars[col] = df_vars[col].astype(str).str.strip().str.lower().map(skala)

df_vars = df_vars.dropna()
print(f"\nTotal data valid diproses: {len(df_vars)} responden\n")

print("=== 1. STATISTIK DESKRIPTIF ===")
print(df_vars.describe().round(3))

# 2. PEMODELAN REGRESI LINEAR BERGANDA
model = smf.ols('Y ~ X1 + X2 + X3', data=df_vars).fit()
print("\n=== 2. HASIL REGRESI LINEAR BERGANDA (UJI F, UJI T, R2) ===")
print(model.summary())

# 3. UJI ASUMSI KLASIK (5 UJI SESUAI SLIDE DOSEN)
print("\n=== 3. UJI ASUMSI KLASIK ===")
reset_test = linear_reset(model, power=2, use_f=True)
print(
    f"RESET Test (Linearitas)   : F = {reset_test.fvalue:.3f}, p-value = {reset_test.pvalue:.4f}")

w_stat, p_shapiro = shapiro(model.resid)
print(
    f"Shapiro-Wilk (Normalitas) : W = {w_stat:.3f}, p-value = {p_shapiro:.4f}")

bp_test = het_breuschpagan(model.resid, model.model.exog)
print(
    f"Breusch-Pagan (Hetero)    : LM = {bp_test[0]:.3f}, p-value = {bp_test[1]:.4f}")

bg_test = acorr_breusch_godfrey(model, nlags=1, result_object=False)
print(
    f"Breusch-Godfrey (Autokor) : LM = {bg_test[0]:.3f}, p-value = {bg_test[1]:.4f}")

X_with_const = sm.add_constant(df_vars[['X1', 'X2', 'X3']])
vif_data = pd.DataFrame({
    'Variabel': X_with_const.columns,
    'VIF': [variance_inflation_factor(X_with_const.values, i) for i in range(X_with_const.shape[1])]
})
print("\nNilai VIF (Multikolinearitas):")
print(vif_data.round(3))

# 4. EVALUASI PREDIKSI (TRAIN-TEST SPLIT 70:30 & RMSE)
train, test = train_test_split(df_vars, test_size=0.3, random_state=42)
model_train = smf.ols('Y ~ X1 + X2 + X3', data=train).fit()
prediksi = model_train.predict(test)
rmse = root_mean_squared_error(test['Y'], prediksi)
print(f"\n=== 4. EVALUASI MODEL (DATA UJI n={len(test)}) ===")
print(f"Nilai RMSE: {rmse:.3f}")

# 5. GRAFIK ILMIAH (PERSIS FORMAT SLIDE 10 DOSEN)
fig, ax = plt.subplots(figsize=(5.5, 4.5), dpi=300)

ax.scatter(model.fittedvalues, df_vars['Y'], color='#1f4e78', alpha=0.8, s=45)
min_val = min(df_vars['Y'].min(), model.fittedvalues.min()) - 0.2
max_val = max(df_vars['Y'].max(), model.fittedvalues.max()) + 0.2
ax.plot([min_val, max_val], [min_val, max_val], color='#8b2635', linewidth=2)

# Label sumbu sesuai standar ilmiah
ax.set_xlabel('Prediksi model (skor)', fontsize=11)
ax.set_ylabel('Aktual (skor)', fontsize=11)

# Hilangkan garis bingkai atas dan kanan (clean look seperti slide 10)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('grafik_regresi.png', dpi=300, bbox_inches='tight')
plt.show()
