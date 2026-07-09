import streamlit as st

# Konfigurasi Halaman
st.set_page_config(page_title="Dashboard", layout="wide")

# Sidebar
st.sidebar.image("https://via.placeholder.com/150", width=120)  # Ganti dengan foto profil
st.sidebar.title("Kedai XYZ")
st.sidebar.write("Menyediakan Kuliner Khas Jepang")

st.sidebar.markdown("---")
st.sidebar.page_link("main.py", label="Home", icon="🏠")
st.sidebar.page_link("pages/clustering_customer.py", label="Pengelompokan Pelanggan", icon="📊")
st.sidebar.page_link("pages/association_rules.py", label="Rekomendasi Menu", icon="🍱")

# Konten Utama
st.write("# ウェブサイトへようこそ - 顧客分類とメニューの提案! ^^")
st.write("# Selamat datang di Website Pengelompokan Pelanggan dan Rekomendasi Menu! ^^")