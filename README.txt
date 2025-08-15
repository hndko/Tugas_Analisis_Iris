README - Tugas K-Means Iris
=================================================
Struktur Folder:
- Dataset/iris.csv             : Dataset Iris lokal (dibuat otomatis dari scikit-learn)
- Code/kmeans_iris.py          : Script Python K-Means (unsupervised)
- Images/elbow_method.png      : Grafik Metode Elbow
- Images/hasil_cluster.png     : Visualisasi hasil clustering (k=3)
- Report/Laporan_KMeans_Iris.docx : Laporan analisis Word
- Report/cluster_summary.csv   : Ringkasan statistik tiap cluster

Cara Menjalankan:
1. Pastikan Python 3.x terpasang.
2. Install paket:
   pip install pandas scikit-learn matplotlib python-docx
3. Dari folder root, jalankan:
   python Code/kmeans_iris.py

Catatan:
- Script menggunakan dataset lokal di ./Dataset/iris.csv
- Jumlah cluster default = 3 (sesuai karakteristik dataset Iris)
- Gambar dan ringkasan akan tersimpan otomatis.
