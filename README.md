# Workflow-CI
---
## Kriteria 3: Membuat Workflow CI
Setelah membuat dan memastikan file modelling.py berjalan dengan baik, selanjutnya Anda harus membuat workflow CI menggunakan MLflow Project agar dapat melakukan re-training model secara otomatis ketika trigger dipantik. 

Silakan Anda buat sebuah project repository baru di GitHub dengan struktur seperti berikut ini.

```
Workflow-CI
├── .workflow (jika dibutuhkan)
├── MLProject (folder)
    ├── modelling.py
    ├── conda.yaml
    ├── MLProject
    ├── namadataset_preprocessing (folder atau file hasil preprocessing)
    └── Tautan ke Docker Hub (misalnya bisa taruh di file teks README atau sejenisnya)
```
