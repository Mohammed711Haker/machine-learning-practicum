import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt # type: ignore
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg # type: ignore

class SegmentasiPelangganApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Segmentasi Pelanggan E-commerce - K-Means Clustering")
        self.root.geometry("1200x700")
        
        # Data akan disimpan dalam list of dict
        self.customers_data = []
        self.create_input_frame()
        self.create_result_frame()
        
    def create_input_frame(self):
        # Frame input data
        input_frame = ttk.LabelFrame(self.root, text="Input Data Pelanggan (5 Pelanggan)", padding=10)
        input_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        # Header tabel
        headers = ["Pelanggan", "Jml Transaksi (1 bln)", "Total Belanja (juta Rp)", 
                   "Jml Klik/Like", "Lama Member (bulan)"]
        for col, header in enumerate(headers):
            ttk.Label(input_frame, text=header, font=("Arial", 10, "bold")).grid(row=0, column=col, padx=5, pady=5)
        
        # Baris input untuk 5 pelanggan
        self.entries = []
        for i in range(5):
            row_entries = []
            # ID Pelanggan
            id_entry = ttk.Entry(input_frame, width=10)
            id_entry.grid(row=i+1, column=0, padx=5, pady=2)
            id_entry.insert(0, f"P{i+1}")
            row_entries.append(id_entry)
            
            # Transaksi
            trans_entry = ttk.Entry(input_frame, width=12)
            trans_entry.grid(row=i+1, column=1, padx=5, pady=2)
            trans_entry.insert(0, str([5,20,2,15,1][i]))
            row_entries.append(trans_entry)
            
            # Total belanja
            total_entry = ttk.Entry(input_frame, width=12)
            total_entry.grid(row=i+1, column=2, padx=5, pady=2)
            total_entry.insert(0, str([2.5,8.0,0.8,9.0,0.2][i]))
            row_entries.append(total_entry)
            
            # Klik
            klik_entry = ttk.Entry(input_frame, width=12)
            klik_entry.grid(row=i+1, column=3, padx=5, pady=2)
            klik_entry.insert(0, str([120,500,30,600,10][i]))
            row_entries.append(klik_entry)
            
            # Lama member
            member_entry = ttk.Entry(input_frame, width=12)
            member_entry.grid(row=i+1, column=4, padx=5, pady=2)
            member_entry.insert(0, str([24,36,6,48,3][i]))
            row_entries.append(member_entry)
            
            self.entries.append(row_entries)
        
        # Tombol proses
        btn_frame = ttk.Frame(input_frame)
        btn_frame.grid(row=6, column=0, columnspan=5, pady=10)
        ttk.Button(btn_frame, text="Proses Clustering", command=self.run_clustering).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Reset ke Contoh Awal", command=self.reset_example).pack(side="left", padx=5)
        
    def create_result_frame(self):
        # Frame hasil
        result_frame = ttk.LabelFrame(self.root, text="Hasil Clustering", padding=10)
        result_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        # Treeview untuk hasil cluster per pelanggan
        self.tree = ttk.Treeview(result_frame, columns=("Pelanggan", "Cluster", "Interpretasi"), show="headings", height=6)
        self.tree.heading("Pelanggan", text="Pelanggan")
        self.tree.heading("Cluster", text="Cluster")
        self.tree.heading("Interpretasi", text="Interpretasi")
        self.tree.column("Pelanggan", width=100)
        self.tree.column("Cluster", width=100)
        self.tree.column("Interpretasi", width=300)
        self.tree.pack(fill="x", padx=5, pady=5)
        
        # Frame untuk centroid dan rekomendasi
        centroid_frame = ttk.Frame(result_frame)
        centroid_frame.pack(fill="both", expand=True, pady=5)
        
        # Label centroid
        ttk.Label(centroid_frame, text="Centroid (Rata-rata per Cluster):", font=("Arial", 10, "bold")).pack(anchor="w")
        self.centroid_text = tk.Text(centroid_frame, height=6, width=80)
        self.centroid_text.pack(fill="x", padx=5, pady=2)
        
        ttk.Label(centroid_frame, text="Rekomendasi Strategi:", font=("Arial", 10, "bold")).pack(anchor="w")
        self.rekomendasi_text = tk.Text(centroid_frame, height=6, width=80)
        self.rekomendasi_text.pack(fill="x", padx=5, pady=2)
        
        # Frame untuk grafik
        graf_frame = ttk.LabelFrame(result_frame, text="Visualisasi (Transaksi vs Total Belanja)", padding=5)
        graf_frame.pack(fill="both", expand=True, pady=5)
        
        self.figure = plt.Figure(figsize=(6,4), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=graf_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        
    def get_data_from_entries(self):
        data = []
        for i, row_entries in enumerate(self.entries):
            try:
                id_pel = row_entries[0].get().strip()
                trans = float(row_entries[1].get())
                total = float(row_entries[2].get())
                klik = float(row_entries[3].get())
                member = float(row_entries[4].get())
                if trans <= 0:
                    raise ValueError("Transaksi harus >0")
                rata = total / trans
                data.append([id_pel, trans, total, rata, klik, member])
            except Exception as e:
                messagebox.showerror("Error", f"Data baris {i+1} tidak valid: {e}")
                return None
        return pd.DataFrame(data, columns=['Pelanggan', 'Jumlah Transaksi', 'Total Belanja (juta)',
                                           'Rata-rata per Transaksi (juta)', 'Jumlah Klik/Like', 'Lama Member (bulan)'])
    
    def run_clustering(self):
        df = self.get_data_from_entries()
        if df is None:
            return
        
        # Fitur untuk clustering
        fitur = ['Jumlah Transaksi', 'Total Belanja (juta)', 'Rata-rata per Transaksi (juta)',
                 'Jumlah Klik/Like', 'Lama Member (bulan)']
        X = df[fitur].values
        
        # Normalisasi
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        # K-Means dengan K=3
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        df['Cluster'] = labels
        
        # Centroid asli
        centroids_scaled = kmeans.cluster_centers_
        centroids = scaler.inverse_transform(centroids_scaled)
        
        # Tampilkan hasil di treeview
        for row in self.tree.get_children():
            self.tree.delete(row)
        for _, row in df.iterrows():
            cluster = int(row['Cluster'])
            interp = self.get_interpretasi_singkat(cluster, centroids[cluster])
            self.tree.insert("", "end", values=(row['Pelanggan'], cluster, interp))
        
        # Tampilkan centroid
        centroid_df = pd.DataFrame(centroids, columns=fitur)
        centroid_df.insert(0, 'Cluster', [0,1,2])
        self.centroid_text.delete(1.0, tk.END)
        self.centroid_text.insert(tk.END, centroid_df.to_string(index=False, float_format='%.2f'))
        
        # Rekomendasi
        rekom = self.get_rekomendasi(centroids, df['Cluster'].value_counts())
        self.rekomendasi_text.delete(1.0, tk.END)
        self.rekomendasi_text.insert(tk.END, rekom)
        
        # Gambar scatter plot
        self.ax.clear()
        colors = ['red', 'orange', 'green']
        for i in range(3):
            subset = df[df['Cluster'] == i]
            self.ax.scatter(subset['Jumlah Transaksi'], subset['Total Belanja (juta)'],
                           c=colors[i], label=f'Cluster {i}', s=80, edgecolors='black')
            for _, row in subset.iterrows():
                self.ax.annotate(row['Pelanggan'], (row['Jumlah Transaksi'], row['Total Belanja (juta)']),
                                xytext=(5,5), textcoords='offset points', fontsize=8)
        self.ax.set_xlabel('Jumlah Transaksi (per bulan)')
        self.ax.set_ylabel('Total Belanja (juta Rp)')
        self.ax.set_title('Segmentasi Pelanggan - K-Means')
        self.ax.legend()
        self.ax.grid(True, linestyle='--', alpha=0.7)
        self.canvas.draw()
        
    def get_interpretasi_singkat(self, cluster, centroid):
        if centroid[0] > 12 and centroid[1] > 6 and centroid[3] > 400:
            return "VIP / Super Aktif"
        elif centroid[0] <= 3 and centroid[1] <= 1.5 and centroid[3] < 50:
            return "Member Baru / Jarang"
        elif centroid[0] >= 3 and centroid[0] <= 10 and centroid[1] >= 1 and centroid[1] <= 5:
            return "Pelanggan Rutin Sedang"
        else:
            return "Kelompok Unik"
    
    def get_rekomendasi(self, centroids, counts):
        teks = ""
        for i in range(3):
            cent = centroids[i]
            anggota = counts.get(i, 0)
            teks += f"\n--- Cluster {i} ({anggota} pelanggan) ---\n"
            teks += f"Rata-rata transaksi: {cent[0]:.1f}, Total belanja: {cent[1]:.1f} juta, Klik: {cent[3]:.0f}, Member: {cent[4]:.1f} bulan\n"
            if cent[0] > 12 and cent[1] > 6 and cent[3] > 400:
                teks += "Strategi: Program loyalitas, gratis ongkir, poin reward.\n"
            elif cent[0] <= 3 and cent[1] <= 1.5 and cent[3] < 50:
                teks += "Strategi: Diskon selamat datang, rekomendasi produk populer.\n"
            elif cent[0] >= 3 and cent[0] <= 10 and cent[1] >= 1 and cent[1] <= 5:
                teks += "Strategi: Bundling produk, promo berkala.\n"
            else:
                teks += "Strategi: Analisis lanjutan, campaign A/B testing.\n"
        return teks
    
    def reset_example(self):
        contoh = [
            ["P1", "5", "2.5", "120", "24"],
            ["P2", "20", "8.0", "500", "36"],
            ["P3", "2", "0.8", "30", "6"],
            ["P4", "15", "9.0", "600", "48"],
            ["P5", "1", "0.2", "10", "3"]
        ]
        for i, row_entries in enumerate(self.entries):
            row_entries[0].delete(0, tk.END); row_entries[0].insert(0, contoh[i][0])
            row_entries[1].delete(0, tk.END); row_entries[1].insert(0, contoh[i][1])
            row_entries[2].delete(0, tk.END); row_entries[2].insert(0, contoh[i][2])
            row_entries[3].delete(0, tk.END); row_entries[3].insert(0, contoh[i][3])
            row_entries[4].delete(0, tk.END); row_entries[4].insert(0, contoh[i][4])
        self.run_clustering()

if __name__ == "__main__":
    root = tk.Tk()
    app = SegmentasiPelangganApp(root)
    root.mainloop()