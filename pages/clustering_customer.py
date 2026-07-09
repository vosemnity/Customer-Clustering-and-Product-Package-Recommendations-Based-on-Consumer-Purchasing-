import pickle
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from scipy.spatial.distance import cdist, pdist, squareform
from statsmodels.stats.outliers_influence import variance_inflation_factor

st.set_page_config(page_title="Clustering Customer", layout="wide")

# Sidebar
st.sidebar.page_link("main.py", label="Home", icon="🏠")
st.sidebar.page_link("pages/clustering_customer.py", label="Pengelompokan Pelanggan", icon="📊")
st.sidebar.page_link("pages/association_rules.py", label="Rekomendasi Menu", icon="🍱")

st.write("# 🔍 K-Prototype Clustering Customer")
st.write("Upload file transaksi pelanggan untuk menemukan klaster pelanggan dari pola pembelian menggunakan K-Prototype.")

# File uploader
uploaded_file = st.file_uploader("📂 Upload file Excel (.xlsx)", type=["xlsx"])

if uploaded_file:
    # Read the uploaded file
    df = pd.read_excel(uploaded_file)
    st.success("✅ File berhasil diunggah!")
    st.subheader("📄 Dataset Awal")
    st.dataframe(df)
    
    # Data preprocessing
    with st.expander("🔄 Data Preprocessing", expanded=False):
        # Check missing values
        st.write("### 🗂️Missing Values Check")
        missing_values = df.isnull().sum()
        st.write(missing_values)
        
        # Drop missing values
        data_cleaned = df.dropna()
        st.write(f"\nData setelah menghilangkan missing values: {data_cleaned.shape}")
        
        # Check duplicates
        st.write("### ❗Duplicate Data Check")
        duplicates = data_cleaned.duplicated().sum()
        st.write(f"Jumlah duplikasi: {duplicates}")
        data_cleaned
    
    # Feature engineering
    with st.expander("🛠️ Feature Engineering Steps", expanded=False):
        st.write("📌 Berikut ini adalah langkah-langkah Feature Engineering:")
        #UNTUK DATA NUMERIK
        # 1. Hitung jumlah produk
        data_cleaned['Jumlah Produk'] = data_cleaned['Produk'].apply(lambda x: len(x.split(',')))
        st.success("✅ Kolom Jumlah Produk berhasil ditambahkan.")
       
        # 2. Hitung durasi pembayaran (dalam detik)
        # Konversi kolom waktu ke datetime
        data_cleaned['Waktu Order'] = pd.to_datetime(data_cleaned['Waktu Order'], dayfirst=True, errors='coerce')
        data_cleaned['Waktu Bayar'] = pd.to_datetime(data_cleaned['Waktu Bayar'], dayfirst=True, errors='coerce')

        def hitung_selisih_waktu(waktu_order, waktu_bayar):
            selisih = waktu_bayar - waktu_order
            selisih_detik = int(selisih.total_seconds()) if not pd.isna(selisih) else np.nan
            return selisih_detik
        
        data_cleaned['Lama Pembayaran'] = data_cleaned.apply(
            lambda row: hitung_selisih_waktu(row['Waktu Order'], row['Waktu Bayar']),
            axis=1
        )
        st.success("✅ Kolom 'Lama Pembayaran' berhasil dihitung.")
        
        #UNTUK DATA KATEGORIK
        # 3. Time Extraction & Tranformation
        # Extract datetime features
        # Mengetahui Tanggal, Bulan, Jam, Kategori Waktu, dan Hari menggunakan .dt accessor
        data_cleaned['Waktu Order'] = pd.to_datetime(data_cleaned['Waktu Order'], dayfirst=True)
        data_cleaned['Tanggal'] = data_cleaned['Waktu Order'].dt.day
        data_cleaned['Bulan'] = data_cleaned['Waktu Order'].dt.month
        data_cleaned['Jam'] = data_cleaned['Waktu Order'].dt.strftime('%H:%M')
        
        # Membuat kategori weekend/weekday
        data_cleaned['Hari'] = data_cleaned['Waktu Order'].dt.weekday
        data_cleaned['Kategori Hari'] = data_cleaned['Hari'].apply(lambda x: 'Weekend' if x >= 5 else 'Weekday')
        st.success("✅ Kolom 'Kategori Hari' berhasil ditambahkan.")

        # 5. Label Encoding
        # Jenis Order
        kategori_mapping = {
            'Table': 0, 'Bungkus': 1, 'Ojek Online - ShopeeFood Terbaru': 2,
            'Lainnya': 3, 'Free Table': 4, 'Ojek Online - GrabFood Harga Baru': 5,
            'Ojek Online - GoFood Harga Baru': 6, 'Ojek Online': 7
        }
        data_cleaned['Jenis Order'] = data_cleaned['Jenis Order'].map(kategori_mapping)
        st.success("✅ Kolom 'Jenis Order' berhasil ditambahkan.")

        # Metode Pembayaran
        kategori_pembayaran = {
            'Kartu Debit/Kredit - GOPAY': 0, 'Cash': 1,
            'Kartu Debit/Kredit - SHOPEEFOOD': 2, 'Kartu Debit/Kredit - OVO DRIVER ': 3,
            'Kartu Debit/Kredit - BLI-BLI': 4, 'Kartu Debit/Kredit - OVO': 5,
            'Kartu Debit/Kredit - GOPAY DRIVER': 6, 'Kartu Debit/Kredit - SHOPEEPAY': 7,
            'Cash - BLI-BLI,Kartu Debit/Kredit': 8
        }
        data_cleaned['Metode Pembayaran'] = data_cleaned['Metode Pembayaran'].map(kategori_pembayaran).astype('Int64')
        st.success("✅ Kolom 'Metode Pembayaran' berhasil ditambahkan.")

        #Kategori Hari
        kategori_hari = {'Weekday': 0, 'Weekend': 1}
        data_cleaned['Kategori Hari'] = data_cleaned['Kategori Hari'].map(kategori_hari)
        st.success("✅ Kolom 'Kategori Hari' berhasil ditambahkan.")

        # Kategori Waktu
        data_cleaned['Jam'] = data_cleaned['Waktu Order'].dt.hour
        def kategori_waktu(jam):
            if 16 <= jam <= 17: return 0
            elif 18 <= jam <= 19: return 1
            elif 20 <= jam <= 23: return 2
            else: return 'Unknown'
        data_cleaned['Kategori Waktu'] = data_cleaned['Jam'].apply(kategori_waktu)
        st.success("✅ Kolom 'Kategori Waktu' berhasil ditambahkan.")

      # 📦 Drop Kolom yang Tidak Digunakan
    with st.expander("📉 Drop Kolom Tidak Relevan", expanded=True):
        st.write("🧹 Menghapus kolom yang tidak relevan untuk pemodelan:")
        cols_to_drop = ['No. Transaksi', 'Waktu Order', 'Waktu Bayar', 'Tanggal', 'Produk', 'Hari', 'Jam', 'Total Penjualan']
        data_pemodelan = data_cleaned.drop(columns=cols_to_drop, inplace=False)

    st.success(f"✅ Kolom berikut telah dihapus: {', '.join(cols_to_drop)}")

    # 📊 Tampilkan Dataset Hasil Feature Engineering & Hapus Kolom
    with st.expander("🧾 Dataset Hasil Feature Engineering & Hapus Kolom Yang Tidak Digunakan", expanded=True):
        st.write("Berikut adalah dataset akhir hasil dari seluruh proses feature engineering:")
        st.dataframe(data_pemodelan, use_container_width=True)

    # 1. Tampilkan jumlah missing values sebelum di-drop
    st.subheader("📌 Jumlah Missing Values Sebelum Dibersihkan:")
    missing_before = data_cleaned.isnull().sum()
    st.dataframe(missing_before[missing_before > 0])

    # 2. Hapus kolom yang tidak digunakan
    cols_to_drop = ['No. Transaksi', 'Waktu Order', 'Waktu Bayar', 'Tanggal', 'Produk', 'Hari', 'Jam', 'Total Penjualan']
    data_cleaned = data_cleaned.drop(columns=cols_to_drop, inplace=False)

    # 3. Drop missing values
    data_pemodelan = data_cleaned.dropna()

    # 4. Tampilkan jumlah missing values setelah dibersihkan
    st.subheader("✅ Jumlah Missing Values Setelah Dibersihkan:")
    missing_after = data_pemodelan.isnull().sum()
    st.dataframe(missing_after[missing_after > 0])

    # 5. Tampilkan dataset akhir
    st.subheader("🗂️ Dataset Akhir Siap Digunakan untuk Pemodelan:")
    st.dataframe(data_pemodelan, use_container_width=True)


    with st.expander("📉 Normalisasi Data", expanded=True):
        st.write("Normalisasi dilakukan pada kolom numerik dengan metode log1p .")

    # Simpan salinan data sebelum normalisasi
    data_sebelum_normalisasi = data_pemodelan.copy()

# Normalisasi data 
    num_cols = ['Lama Pembayaran', 'Jumlah Produk']
    data_pemodelan['Lama Pembayaran'] = np.log1p(data_pemodelan['Lama Pembayaran']).astype(int)

    # Tampilkan data sebelum normalisasi
    st.subheader("📂 Dataset Sebelum Normalisasi")
    st.dataframe(data_sebelum_normalisasi[num_cols], use_container_width=True)

    # Tampilkan data sesudah normalisasi
    st.subheader("📂 Dataset Setelah Normalisasi")
    st.dataframe(data_pemodelan[num_cols], use_container_width=True)


    # Memisahkan data numerical and categorical 
    numerical_cols = ['Jumlah Produk', 'Lama Pembayaran']
    categorical_cols = ['Jenis Order', 'Metode Pembayaran', 'Bulan', 'Kategori Waktu', 'Kategori Hari']
    
    # Prepare data for clustering
    numerical_data = data_pemodelan[numerical_cols].values
    encoder = OrdinalEncoder()
    encoded_data = encoder.fit_transform(data_pemodelan[categorical_cols])
    combined_data = np.hstack((numerical_data, encoded_data))
    categorical_indices = list(range(numerical_data.shape[1], combined_data.shape[1]))
    
    # Load pickle file with clustering model
    try:
        with open('clustering_modelOR2.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        # Extract elbow costs and cluster range from the pickle
        costs = model_data['costs']
        cluster_range = model_data['list(cluster_range)']
        optimal_clusters = model_data['optimal_clusters']
        
        # Plot the elbow curve from the pickle file data
        st.write("### 📊 Elbow Curve")
        plt.figure(figsize=(8, 6))
        plt.plot(cluster_range, costs, marker='o')
        plt.title('Elbow Curve')
        plt.xlabel('Number of Clusters')
        plt.ylabel('Cost')
        st.pyplot(plt)
        
    except FileNotFoundError:
        st.error("Model pickle file ('clustering_modelOR2.pkl') not found. Please upload the model file.")
    
    # Determine optimal clusters
    optimal_clusters = np.argmin(np.diff(costs)) + 2
    st.success(f"Suggested optimal number of clusters: {optimal_clusters}")
    
st.title("Hasil Clustering K-Prototypes")

# Load all models with different k
try:
    with open('clustering_modelBISMILLAH.pkl', 'rb') as f:
        all_models = pickle.load(f)

    if not isinstance(all_models, dict):
        st.error("File pickle tidak dalam format dictionary model.")
        all_models = {}
    else:
        st.success("Model berhasil dimuat.")
except Exception as e:
    st.error(f"Terjadi kesalahan saat memuat model: {e}")
    all_models = {}

# Slider untuk memilih jumlah cluster
if all_models:
    k = st.slider("Pilih jumlah cluster:", min_value=2, max_value=5, value=2, step=1)

    if k in all_models:
        model_info = all_models[k]

        st.markdown(f"## Hasil Clustering untuk {k} Cluster")

        # Jumlah anggota per cluster
        st.markdown("### Jumlah Anggota per Cluster")
        cluster_counts = model_info['value_counts']
        st.bar_chart(cluster_counts)

        # Tampilkan centroid
        st.markdown("### Centroid Tiap Cluster")      
centroids = model_info['centroids']

if isinstance(centroids, pd.DataFrame):
        st.dataframe(centroids.style.format(precision=2))  # tampilkan tabel centroid dengan pembulatan 2 angka
elif isinstance(centroids, (list, np.ndarray)):
    for idx, centroid in enumerate(centroids):
        st.markdown(f"*Cluster {idx}*")
        st.write(centroid)
else:
    st.warning("Format centroid tidak dikenali.")


# Load file pickle
with open('clustering_modelBISMILLAH.pkl', 'rb') as f:
    all_models = pickle.load(f)

#Ringkasan karakteristik pelanggan berdasarkan clusternya
st.title("Ringkasan Karakteristik Cluster")
cluster_choice = st.selectbox("Pilih jumlah cluster:", options=[2, 3, 4, 5])

# Ambil data sesuai pilihan
model = all_models[cluster_choice]
value_counts = model['value_counts']
centroids = model['centroids']

# Tampilkan value_counts
st.subheader(f"Jumlah Pelanggan per Cluster (k = {cluster_choice})")
st.dataframe(value_counts.rename("Jumlah Pelanggan"))

# Tampilkan centroid
st.subheader("Centroid Setiap Cluster")
st.dataframe(centroids.style.format(precision=2))

# Tampilkan ringkasan otomatis
st.subheader("Jumlah Anggota Tiap Cluster")

for cluster_id in value_counts.index:
    st.markdown(f"*Cluster {cluster_id}* ({value_counts[cluster_id]} pelanggan):")
    centroid = centroids.loc[cluster_id]
    
    # Interpretasi otomatis sederhana
    jumlah_produk = centroid['Jumlah Produk']
    lama_pembayaran = centroid['Lama Pembayaran']
    jenis_order = int(centroid['Jenis Order'])
    metode_pembayaran = int(centroid['Metode Pembayaran'])
    bulan = int(centroid['Bulan'])
    kategori_waktu = int(centroid['Kategori Waktu'])
    kategori_hari = int(centroid['Kategori Hari'])

    # Buat deskripsi otomatis
    # Mapping label
jenis_order_labels = {
    0: 'Table',
    1: 'Bungkus',
    2: 'Ojek Online - ShopeeFood Terbaru',
    3: 'Lainnya',
    4: 'Free Table',
    5: 'Ojek Online - GrabFood Harga Baru',
    6: 'Ojek Online - GoFood Harga Baru',
    7: 'Ojek Online'
}

metode_pembayaran_labels = {
    0: 'GOPAY',
    1: 'Cash',
    2: 'SHOPEEFOOD',
    3: 'OVO DRIVER',
    4: 'BLI-BLI',
    5: 'OVO',
    6: 'GOPAY DRIVER',
    7: 'SHOPEEPAY',
    8: 'Cash + BLI-BLI'
}

kategori_waktu_labels = {
    0: 'Afternoon',
    1: '',
    2: 'Night'
}

kategori_hari_labels = {
    0: 'Weekday',
    1: 'Weekend'
}

# Tampilkan ringkasan otomatis
st.subheader("Ringkasan Otomatis Karakteristik Cluster")

for cluster_id in value_counts.index:
    st.markdown(f"Cluster {cluster_id} ({value_counts[cluster_id]} pelanggan):")
    centroid = centroids.loc[cluster_id]

    # Ambil nilai centroid
    jumlah_produk = centroid['Jumlah Produk']
    lama_pembayaran = centroid['Lama Pembayaran']
    jenis_order = int(centroid['Jenis Order'])
    metode_pembayaran = int(centroid['Metode Pembayaran'])
    bulan = int(centroid['Bulan'])
    kategori_waktu = int(centroid['Kategori Waktu'])
    kategori_hari = int(centroid['Kategori Hari'])

    # Interpretasi otomatis
    deskripsi = []
    if jumlah_produk > 2:
        deskripsi.append("pembeli besar")
    elif jumlah_produk > 0.5:
        deskripsi.append("pembeli menengah")
    else:
        deskripsi.append("pembeli ringan")

    if lama_pembayaran < 1:
        deskripsi.append("pembayar cepat")
    else:
        deskripsi.append("pembayar lambat")

    # Label kategori
    waktu_transaksi = kategori_waktu_labels.get(kategori_waktu, "Tidak diketahui")
    hari_transaksi = kategori_hari_labels.get(kategori_hari, "Tidak diketahui")
    jenis_order_label = jenis_order_labels.get(jenis_order, f"Kode tidak dikenal ({jenis_order})")
    metode_pembayaran_label = metode_pembayaran_labels.get(metode_pembayaran, f"Kode tidak dikenal ({metode_pembayaran})")

    # Tampilkan ringkasan
    st.write(f"- Rata-rata beli: {jumlah_produk:.2f} produk ({deskripsi[0]}),")
    st.write(f"- Lama bayar: {lama_pembayaran:.2f} detik ({deskripsi[1]}),")
    st.write(f"- Jenis order: {jenis_order_label}, Metode bayar: {metode_pembayaran_label},")
    st.write(f"- Bulan paling aktif: bulan ke-{bulan},")
    st.write(f"- Waktu transaksi: {waktu_transaksi},")
    st.write(f"- Hari transaksi: {hari_transaksi}.\n")


    
    # Download clustered data
    if 'clustered_data' in st.session_state:
        st.write("### Download Clustered Data")
        clustered_data = st.session_state['clustered_data']
        
        # Convert to CSV
        csv = clustered_data.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="Download clustered data as CSV",
            data=csv,
            file_name='clustered_customers.csv',
            mime='text/csv'
        )
    