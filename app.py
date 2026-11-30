import os
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

NUM_COLS = ['tenure', 'MonthlyCharges', 'TotalCharges']
DEFAULT_PATH = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
WARNA = plt.cm.tab10

st.set_page_config(page_title='K-Prototypes Telco Churn', layout='wide')


@st.cache_data(show_spinner=False)
def bersihkan(df):
    df = df.copy()
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    n_missing = int(df['TotalCharges'].isna().sum())
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    return df, n_missing


@st.cache_data(show_spinner=False)
def siapkan(df):
    cat_cols = [c for c in df.columns if c not in NUM_COLS + ['customerID', 'Churn']]
    df_model = df[NUM_COLS + cat_cols].copy()
    scaler = StandardScaler()
    df_scaled = df_model.copy()
    df_scaled[NUM_COLS] = scaler.fit_transform(df_model[NUM_COLS])
    cat_idx = list(range(len(NUM_COLS), df_model.shape[1]))
    return df_scaled, cat_cols, cat_idx, scaler


@st.cache_data(show_spinner=False)
def hitung_cost(X, cat_idx, k_values, n_init, init, seed):
    costs = []
    for k in k_values:
        m = KPrototypes(n_clusters=k, init=init, n_init=n_init, random_state=seed, n_jobs=-1)
        m.fit(X, categorical=cat_idx)
        costs.append(m.cost_)
    return costs


@st.cache_data(show_spinner=False)
def latih(X, cat_idx, k, n_init, init, seed):
    m = KPrototypes(n_clusters=k, init=init, n_init=n_init, random_state=seed, n_jobs=-1)
    labels = m.fit_predict(X, categorical=cat_idx)
    return labels, m.cost_, m.n_iter_, m.cluster_centroids_


@st.cache_data(show_spinner=False)
def proyeksi_pca(df_scaled, seed):
    enc = pd.get_dummies(df_scaled).astype(float)
    pca = PCA(n_components=2, random_state=seed)
    return pca.fit_transform(enc), pca.explained_variance_ratio_


st.title('Clustering K-Prototypes: Telco Customer Churn')
st.markdown('**Nama:** Audrey Alexandro  \n**NRP:** 5003241056')

with st.sidebar:
    st.header('Pengaturan')
    upload = st.file_uploader('Dataset (CSV)', type='csv')
    seed = st.number_input('Random state', value=1056, step=1)
    init = st.selectbox('Metode inisialisasi', ['Huang', 'Cao'])
    k_min, k_max = st.slider('Rentang k (elbow)', 2, 12, (2, 10))
    n_init_elbow = st.number_input('n_init elbow', 1, 20, 5)
    k_opt = st.number_input('Jumlah klaster (k)', 2, 12, 3)
    n_init_final = st.number_input('n_init model akhir', 1, 30, 10)

if upload is not None:
    raw = pd.read_csv(upload)
elif os.path.exists(DEFAULT_PATH):
    raw = pd.read_csv(DEFAULT_PATH)
else:
    st.info('Unggah file WA_Fn-UseC_-Telco-Customer-Churn.csv melalui sidebar.')
    st.stop()

df, n_missing = bersihkan(raw)
df_scaled, cat_cols, cat_idx, scaler = siapkan(df)
X = df_scaled.to_numpy()

tab_data, tab_elbow, tab_model, tab_viz = st.tabs(['Data', 'Elbow', 'Model dan Profil', 'Visualisasi'])

with tab_data:
    c1, c2, c3 = st.columns(3)
    c1.metric('Jumlah baris', df.shape[0])
    c2.metric('Jumlah kolom', df.shape[1])
    c3.metric('Missing TotalCharges', n_missing)
    st.dataframe(df.head(20), width='stretch')
    st.write('Variabel numerik:', NUM_COLS)
    st.write('Variabel kategorik:', cat_cols)
    st.dataframe(df_scaled[NUM_COLS].describe().round(3), width='stretch')

with tab_elbow:
    if st.button('Hitung elbow'):
        k_values = tuple(range(k_min, k_max + 1))
        with st.spinner('Menghitung cost untuk setiap k...'):
            costs = hitung_cost(X, tuple(cat_idx), k_values, n_init_elbow, init, int(seed))
        elbow = pd.DataFrame({'k': k_values, 'cost': costs})
        elbow['penurunan_%'] = (-elbow['cost'].pct_change() * 100).round(2)
        st.session_state['elbow'] = elbow
    if 'elbow' in st.session_state:
        elbow = st.session_state['elbow']
        st.dataframe(elbow.round(2), width='stretch', hide_index=True)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(elbow['k'], elbow['cost'], marker='s', color='navy')
        ax.set_xticks(elbow['k'])
        ax.set_xlabel('Jumlah klaster (k)')
        ax.set_ylabel('Cost')
        ax.set_title('Elbow K-Prototypes - Telco Churn')
        ax.grid(alpha=0.3)
        st.pyplot(fig)

with st.spinner('Melatih model K-Prototypes...'):
    labels, cost, n_iter, centroids = latih(X, tuple(cat_idx), int(k_opt), n_init_final, init, int(seed))
df['Cluster'] = labels

with tab_model:
    c1, c2 = st.columns(2)
    c1.metric('Cost akhir', f'{cost:.2f}')
    c2.metric('Iterasi', int(n_iter))
    st.subheader('Prototipe klaster')
    proto = pd.DataFrame(centroids, columns=NUM_COLS + cat_cols)
    proto[NUM_COLS] = scaler.inverse_transform(proto[NUM_COLS].astype(float))
    proto.index.name = 'Cluster'
    proto[NUM_COLS] = proto[NUM_COLS].round(2)
    st.dataframe(proto.astype(str).T, width='stretch')
    st.subheader('Profil klaster')
    profil = df.groupby('Cluster')[NUM_COLS].mean().round(2)
    profil['jumlah'] = df['Cluster'].value_counts().sort_index()
    st.dataframe(profil, width='stretch')
    if 'Churn' in df.columns:
        churn_rate = pd.crosstab(df['Cluster'], df['Churn'], normalize='index').round(3)
        st.caption('Churn tidak dipakai dalam pembentukan klaster, hanya untuk interpretasi.')
        st.dataframe(churn_rate, width='stretch')
    st.download_button('Unduh hasil klaster (CSV)', df.to_csv(index=False).encode('utf-8'),
                       file_name='hasil_kprototypes.csv', mime='text/csv')

with tab_viz:
    clusters = sorted(df['Cluster'].unique())
    col_a, col_b = st.columns(2)

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    for c in clusters:
        sub = df[df['Cluster'] == c]
        ax1.scatter(sub['tenure'], sub['MonthlyCharges'], s=12, alpha=0.5,
                    color=WARNA(c), label=f'Klaster {c} (n={len(sub)})')
    ax1.set_xlabel('tenure (bulan)')
    ax1.set_ylabel('MonthlyCharges')
    ax1.set_title('tenure vs MonthlyCharges')
    ax1.legend()
    ax1.grid(alpha=0.3)
    col_a.pyplot(fig1)

    Z, var = proyeksi_pca(df_scaled, int(seed))
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    for c in clusters:
        m = (df['Cluster'] == c).to_numpy()
        ax2.scatter(Z[m, 0], Z[m, 1], s=12, alpha=0.5, color=WARNA(c), label=f'Klaster {c}')
    ax2.set_xlabel(f'PC1 ({var[0] * 100:.1f}%)')
    ax2.set_ylabel(f'PC2 ({var[1] * 100:.1f}%)')
    ax2.set_title('Proyeksi PCA')
    ax2.legend()
    ax2.grid(alpha=0.3)
    col_b.pyplot(fig2)

    if 'Churn' in df.columns:
        rate = pd.crosstab(df['Cluster'], df['Churn'], normalize='index')['Yes'] * 100
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        ax3.bar(rate.index.astype(str), rate.values, color=[WARNA(c) for c in rate.index])
        ax3.set_xlabel('Klaster')
        ax3.set_ylabel('Persentase churn (%)')
        ax3.set_title('Tingkat churn per klaster')
        ax3.grid(axis='y', alpha=0.3)
        st.pyplot(fig3)
