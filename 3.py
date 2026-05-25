import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression

pd.set_option('display.max_columns', None)

# ------------------------------------------------------------
# Загрузка данных (файл data3.xlsx должен находиться в рабочей папке)
# ------------------------------------------------------------
df = pd.read_excel('data3.xlsx')
df.columns = df.columns.str.strip()

# ------------------------------------------------------------
# 1. Интегральные оценки инструментов
# ------------------------------------------------------------
integral_cols = [
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [GitHub]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [GitLab]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Trello]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Jira]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Discord]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Telegram]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Google Docs]',
    'Дайте общую интегральную оценку каждому инструменту для командной работы над IT-проектами.\n(1 – совсем не подходит, 5 – идеально подходит) [Miro]'
]

tool_names = ['GitHub', 'GitLab', 'Trello', 'Jira', 'Discord', 'Telegram', 'Google Docs', 'Miro']
rename_integral = dict(zip(integral_cols, tool_names))
mat_integral = df[integral_cols].rename(columns=rename_integral)

# ------------------------------------------------------------
# Визуализация средних интегральных оценок инструментов
# ------------------------------------------------------------
mean_scores = mat_integral.mean().sort_values(ascending=False)

plt.figure(figsize=(10, 6))
bars = plt.bar(mean_scores.index, mean_scores.values, color='steelblue', edgecolor='black')
plt.ylim(0, 5.5)
# Добавление числовых подписей на столбцах
for bar, value in zip(bars, mean_scores.values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, f'{value:.2f}',
             ha='center', va='bottom', fontsize=10)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
print('Средние интегральные оценки сохранены в mean_integral_scores.png')

# ------------------------------------------------------------
# 2. Характеристики экспертов
# ------------------------------------------------------------
expert_df = df[['Ваша учебная группа', 'Пол', 'Опыт командной разработки',
                'Основная операционная система для учёбы и проектов',
                'Уровень технического английского',
                'Сколько часов в среднем в неделю вы работаете над групповыми IT-проектами?',
                'Оцените свой общий уровень компетенции в использовании инструментов командной разработки']].copy()
expert_df.columns = ['Группа','Пол','Опыт','ОС','Английский','Часы','Самооценка']

# Числовые кодировки для регрессии
expert_df['Опыт_число'] = expert_df['Опыт'].map({'Нет опыта':0, '1–2 проекта':1, '3–5 проектов':2, 'Более 5 проектов':3}).fillna(1)
expert_df['Английский_число'] = expert_df['Английский'].map({'A1–A2 (базовый)':1, 'B1–B2 (средний)':2, 'C1–C2 (продвинутый)':3}).fillna(2)
expert_df['Самооценка_число'] = pd.to_numeric(expert_df['Самооценка'], errors='coerce')

# ------------------------------------------------------------
# 3. Вспомогательные функции для проверки пригодности данных (KMO, Бартлетт)
# ------------------------------------------------------------
def kmo_value(x):
    """Вычисление общего KMO для матрицы признаков (строки – наблюдения)."""
    x = np.asarray(x)
    n, p = x.shape
    # Корреляционная матрица
    r = np.corrcoef(x, rowvar=False)
    # Обратная корреляционная матрица
    r_inv = np.linalg.inv(r)
    # Частные корреляции
    a = np.dot(r_inv, np.diag(1.0 / np.sqrt(np.diag(r_inv))))
    pcorr = -a / np.sqrt(np.outer(np.diag(a), np.diag(a)))
    np.fill_diagonal(pcorr, 1.0)
    # Сумма квадратов частных корреляций
    pcorr_sum = np.sum(pcorr**2) - p
    # Сумма квадратов исходных корреляций (без диагонали)
    r_sum = np.sum(r**2) - p
    kmo = r_sum / (r_sum + pcorr_sum)
    return kmo

def bartlett_sphericity(x):
    """Критерий сферичности Бартлетта. Возвращает статистику и p-значение."""
    x = np.asarray(x)
    n, p = x.shape
    r = np.corrcoef(x, rowvar=False)
    # Проверка определителя (если 0, статистика бесконечна)
    det = np.linalg.det(r)
    if det <= 0:
        return np.inf, 0.0
    chi2 = - (n - 1 - (2*p + 5)/6) * np.log(det)
    df = p * (p - 1) / 2
    p_val = 1 - stats.chi2.cdf(chi2, df)
    return chi2, p_val

# ------------------------------------------------------------
# 4. Факторный анализ оцениваемых объектов (инструментов)
# ------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(mat_integral)

# Проверка пригодности (необязательно, можно закомментировать)
kmo = kmo_value(X_scaled)
bart_chi, bart_p = bartlett_sphericity(X_scaled)
print(f'KMO = {kmo:.3f}, Bartlett chi2 = {bart_chi:.2f}, p = {bart_p:.5f}')

# PCA с тремя компонентами
pca = PCA(n_components=3)
pca_scores = pca.fit_transform(X_scaled)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)

print('\nОбъяснённая дисперсия:', pca.explained_variance_ratio_)
loadings_df = pd.DataFrame(loadings, index=tool_names, columns=['PC1','PC2','PC3'])
print('\nМатрица нагрузок:')
print(loadings_df)

# Тепловая карта нагрузок
plt.figure(figsize=(10,6))
sns.heatmap(loadings_df, annot=True, cmap='coolwarm', center=0)
plt.tight_layout()
plt.savefig('pca_loadings.png', dpi=150)
plt.show()

# ------------------------------------------------------------
# 5. Факторный анализ экспертов (кластеризация по PCA-счетам)
# ------------------------------------------------------------
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(pca_scores)
expert_df['Cluster'] = clusters

print('\nСредние интегральные оценки по кластерам экспертов:')
cluster_means = mat_integral.copy()
cluster_means['Cluster'] = clusters
print(cluster_means.groupby('Cluster').mean())

# ------------------------------------------------------------
# 6. Оценка согласованности (Фридман, W Кендалла)
# ------------------------------------------------------------
ranks = mat_integral.rank(axis=1, method='average')
n_experts, n_tools = ranks.shape

R_sum = ranks.sum(axis=0)
mean_R = R_sum.mean()
S = np.sum((R_sum - mean_R)**2)
W = 12 * S / (n_experts**2 * (n_tools**3 - n_tools))
print(f'\nКоэффициент конкордации W = {W:.4f}')

from scipy.stats import friedmanchisquare
friedman_stat, friedman_p = friedmanchisquare(*[mat_integral[tool] for tool in tool_names])
print(f'Статистика Фридмана = {friedman_stat:.2f}, p-value = {friedman_p:.5f}')

chi2 = n_experts * (n_tools - 1) * W
p_chi2 = 1 - stats.chi2.cdf(chi2, n_tools - 1)
print(f'Хи-квадрат для W = {chi2:.2f}, p-value = {p_chi2:.5f}')

# ------------------------------------------------------------
# 7. Пересчёт согласованности после удаления «плохих» экспертов
# ------------------------------------------------------------
mean_ranks = ranks.mean(axis=0)
corrs = ranks.corrwith(mean_ranks, axis=1)
threshold = 0.3
bad_experts = corrs[corrs < threshold].index
print(f'\nПотенциально несогласованных экспертов: {len(bad_experts)} (порог корреляции {threshold})')

good_ranks = ranks.drop(bad_experts)
n_good = len(good_ranks)
R_sum_good = good_ranks.sum(axis=0)
mean_R_good = R_sum_good.mean()
S_good = np.sum((R_sum_good - mean_R_good)**2)
W_good = 12 * S_good / (n_good**2 * (n_tools**3 - n_tools))
print(f'W после удаления = {W_good:.4f}')

good_integral = mat_integral.drop(bad_experts)
friedman_stat_good, p_good = friedmanchisquare(*[good_integral[tool] for tool in tool_names])
print(f'Фридман (чистые данные): stat={friedman_stat_good:.2f}, p={p_good:.5f}')

# ------------------------------------------------------------
# 8. Регрессионный анализ
# ------------------------------------------------------------
# Опыт ~ Интегральные оценки
X_reg = mat_integral
y_reg = expert_df['Опыт_число']
model_exp = LinearRegression().fit(X_reg, y_reg)
print('\nРегрессия: Опыт ~ Интегральные оценки')
for name, coef in zip(tool_names, model_exp.coef_):
    print(f'{name}: {coef:.3f}')
print(f'R² = {model_exp.score(X_reg, y_reg):.3f}')

# Уровень английского ~ Интегральные оценки
y_eng = expert_df['Английский_число']
model_eng = LinearRegression().fit(X_reg, y_eng)
print('\nРегрессия: Английский ~ Интегральные оценки')
print(f'R² = {model_eng.score(X_reg, y_eng):.3f}')

# ------------------------------------------------------------
# 9. ANOVA (пример: влияние опыта на оценку GitHub)
# ------------------------------------------------------------
expert_df['GitHub'] = mat_integral['GitHub']
groups = [expert_df[expert_df['Опыт'] == cat]['GitHub'].dropna() for cat in expert_df['Опыт'].unique()]
if len(groups) >= 2:
    f_stat, anova_p = stats.f_oneway(*groups)
    print(f'\nANOVA: Оценка GitHub по опыту: F={f_stat:.2f}, p={anova_p:.4f}')


