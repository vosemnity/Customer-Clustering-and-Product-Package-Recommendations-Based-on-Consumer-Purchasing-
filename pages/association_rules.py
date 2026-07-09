import streamlit as st
import pandas as pd
import pickle
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

def load_data(file):
    try:
        df = pd.read_excel(file, engine="openpyxl")
        return df
    except Exception as e:
        st.error(f"Error loading file: {e}")
        return None

def preprocess_data(df):
    st.subheader("🔄 Data Preprocessing")
    df_cleaned = df.dropna().drop_duplicates()
    df_cleaned['Waktu Order'] = pd.to_datetime(df_cleaned['Waktu Order'], dayfirst=True)
    df_cleaned['Jam'] = df_cleaned['Waktu Order'].dt.strftime('%H:%M')
    
    def kategori_waktu(time_str):
        hour = int(time_str.split(':')[0])
        if 16 <= hour < 18:
            return 'Afternoon'
        elif 18 <= hour < 20:
            return 'Evening'
        elif 20 <= hour <= 23:
            return 'Night'
        else:
            return 'Unknown'
    
    df_cleaned['Kategori Waktu'] = df_cleaned['Jam'].apply(kategori_waktu)
    df_cleaned['Item Product'] = df_cleaned['Produk'].apply(lambda x: [item.strip() for item in x.split(',')])
    df_cleaned.drop(columns=['No. Transaksi', 'Waktu Order', 'Waktu Bayar', 'Jenis Order', 'Produk', 'Total Penjualan', 'Metode Pembayaran', 'Jam'], inplace=True)
    return df_cleaned

def filter_data_by_kategori_waktu(df, kategori):
    return df[df["Kategori Waktu"] == kategori]

def load_model(filepath):
    with open(filepath, "rb") as file:
        model = pickle.load(file)
    return model

def main():
    st.title("🔍 FP-Growth Association Rules")
    st.write("Upload file transaksi pelanggan untuk menemukan rekomendasi menu dari pola pembelian pelanggan menggunakan **FP-Growth**.")
    uploaded_file = st.file_uploader("📂 Upload file Excel (.xlsx)", type=["xlsx"])
    
    if uploaded_file is not None:
        df = load_data(uploaded_file)
        
        if df is not None:
            st.subheader("📌 Data yang Diunggah")
            st.dataframe(df.head())
            data_cleaned = preprocess_data(df)
            st.subheader("✅ Data Setelah Preprocessing")
            st.dataframe(data_cleaned.head())
            
            kategori_waktu = st.selectbox("🕒 Pilih Kategori Waktu", ["Afternoon", "Evening", "Night"])
            filtered_data = filter_data_by_kategori_waktu(data_cleaned, kategori_waktu)
            
            st.subheader(f"📊 Data Filtered - {kategori_waktu}")
            st.dataframe(filtered_data)
            
            te = TransactionEncoder()
            te_array = te.fit(filtered_data['Item Product']).transform(filtered_data['Item Product'])
            df_encoded = pd.DataFrame(te_array, columns=te.columns_)
            
            frequent_itemsets = fpgrowth(df_encoded, min_support=0.02, use_colnames=True)
            
            rules_support_confidence = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.5, num_itemsets=len(frequent_itemsets))
            st.subheader("📌 Association Rules (Support & Confidence)")
            st.dataframe(rules_support_confidence[['antecedents', 'consequents', 'support', 'confidence']])
            
            rules_lift = association_rules(frequent_itemsets, metric="lift", min_threshold=1.0, num_itemsets=len(frequent_itemsets))
            st.subheader("📌 Association Rules (Lift)")
            st.dataframe(rules_lift[['antecedents', 'consequents', 'lift']])
            
            # Load the pre-trained model
            try:
                rules_lift = load_model("associationrules_model.pkl")
                st.success("✅ Model berhasil dimuat dari `associationrules_model.pkl`")
            except Exception as e:
                st.error(f"❌ Gagal memuat model: {e}")
                return
            
            menu_list = [
                "Tori Katsu Mentai", "Ocha Reffil", "ETM - Es Teh Manis", "Miso Soup Promo", "Gohan (Nasi Putih)",
                "Premium Japanese Classic Mentai", "Oishii Poku-poku", "Oishii Tori Katsu", "Mineral Water", "Tori Katsu Yakiniku",
                "Tori Katsu Teriyaki", "Mentai Poku-poku", "Gyu no Yakiniku", "Gyu no Teriyaki", "Teriyaki Poku-poku",
                "Miso Soup", "Tori Katsu Kare + Nasi (Harga Normal)", "Tori Karaage M", "Attaka Gyoza S", "Mineral Water", 
            ]
            
            bought_item = st.selectbox("🔍 Pilih menu yang telah dibeli:", menu_list)
            
            if bought_item:
                filtered_rules = rules_lift[rules_lift['antecedents'].apply(lambda x: bought_item in x)]
                if not filtered_rules.empty:
                    best_rule = filtered_rules.sort_values(by='lift', ascending=False).iloc[0]
                    predicted_item = list(best_rule['consequents'])
                    confidence = best_rule['confidence'] * 100  # dari 0.XX ke XX%
                    st.write(f"🛒 Jika membeli **{bought_item}**, ada kemungkinan sebesar **{confidence:.2f}%** juga akan membeli: **{predicted_item}**")
                else:
                    st.write(f"🚫 Tidak ada prediksi barang yang cocok berdasarkan data yang ada untuk **{bought_item}**.")


if __name__ == "__main__":
    main()