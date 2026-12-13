# Data file

Place `hubei_COVID19_dataset.txt` in this folder, next to `Hubei_SEIR_IC_Estimation.m`.

Format: plain text, no header, one row per day, four numeric columns separated by spaces or tabs:

| column | meaning |
|---|---|
| 1 | day (0 to 82) |
| 2 | cumulative confirmed cases |
| 3 | cumulative deaths |
| 4 | cumulative recovered |

The script reads it with `load('hubei_COVID19_dataset.txt')`.

Source of the data: Johns Hopkins University (CSSE) COVID-19 data, Hubei province, China. Model and starting values follow Ali et al. (2020), J. Biol. Dyn. 14(1):389-408, doi:10.1080/17513758.2020.1773000.
