# DUPLICATE & DATA LEAKAGE HANDLING REPORT

## 1. Strategi Penanganan
Prioritas retensi: **`test` > `valid` > `train`**. Anggota *near-duplicate* (`64-bit dHash` identik) di `train` dikeluarkan agar `valid` dan `test` tetap bersih dan tidak pernah bocor ke pelatihan.

## 2. Rekapitulasi 18 Grup Near-Duplicate Lintas Split
- **1 grup** berada pada 4 kelas prioritas (`BrownSpot`):
  - **Dikeluarkan (`train`):** `BrownSpot-387-_jpg.rf.7b975cc05b7c64d6d83d995e8f5156e6.jpg` (`dHash: 0xe3e6c60c80707a62`)
  - **Dipertahankan (`valid`):** `BrownSpot-388-_jpg.rf.d6cd26cb12a1dc5d0df8e747f8dc3d60.jpg`
- **17 grup lainnya** berasal dari kelas `RiceTungro` (otomatis tersaring keluar karena tidak termasuk 4 kelas prioritas).

## 3. Verifikasi Akhir
`cross_split_md5`: **0** | `cross_split_dhash`: **0**.
