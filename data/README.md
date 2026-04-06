# Data

This directory is intentionally left empty. The raw observational data used in this study are publicly available from the National Marine Data Center, National Science and Technology Resource Sharing Platform (NMDCNS-TRSSPC).

## Data Source

- **Platform:** NMDCNS-TRSSPC (国家海洋科学数据中心)
- **URL:** http://mds.nmdis.org.cn/
- **Network:** China Coastal Station Observation Network
- **Temporal coverage:** August 1, 2021 – August 1, 2025
- **Temporal resolution:** Hourly
- **Variables:** Significant Wave Height (m), Wind Speed (m/s), Wind Direction (°), Sea Level Pressure (hPa), Air Temperature (°C)

## Stations

| ID  | Name           | Lat     | Lon     | Sea Area        |
|-----|----------------|---------|---------|-----------------|
| XCS | Xiao Chang Shan| 39.2°N  | 122.7°E | Yellow Sea      |
| LHT | Lao Hu Tan    | 38.9°N  | 121.7°E | Yellow Sea      |
| ZFD | Zhi Fu Dao    | 37.6°N  | 121.4°E | Bohai Sea       |
| XMD | Xiao Mai Dao  | 36.0°N  | 120.4°E | Yellow Sea      |
| LYG | Lian Yun Gang | 34.8°N  | 119.4°E | Yellow Sea      |
| LSI | Lv Si         | 32.1°N  | 121.6°E | East China Sea  |
| SSN | Sheng Shan    | 30.8°N  | 122.8°E | East China Sea  |
| DCN | Da Chen       | 28.5°N  | 121.9°E | East China Sea  |
| NJI | Nan Ji        | 27.5°N  | 121.1°E | East China Sea  |
| BSG | Bei Shuang    | 26.7°N  | 120.3°E | East China Sea  |
| XMN | Xia Men       | 24.5°N  | 118.1°E | Taiwan Strait   |
| DSN | Dong Shan     | 23.8°N  | 117.5°E | South China Sea |
| ZLG | Zhe Lang      | 22.7°N  | 115.6°E | South China Sea |

## How to Obtain the Data

1. Visit http://mds.nmdis.org.cn/ and register for an account.
2. Navigate to the coastal observation data section.
3. Select the 13 stations listed above and the date range 2021-08-01 to 2025-08-01.
4. Download the hourly observation records in `.txt` format.
5. Place the raw `.txt` files in `data/raw/`.

## Preprocessing

After downloading, run:

```bash
python scripts/preprocess.py \
    --data_dir data/raw/ \
    --output_dir data/processed/ \
    --start_date 2021-08-01 \
    --end_date 2025-08-01
```

This will generate one CSV per station in `data/processed/`, ready for model training.
