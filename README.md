# Next-day PM2.5 forecasting for Bihar

Given hourly PM2.5 readings up to 12:00 today, predict PM2.5 at 12:00 tomorrow for 468 stations in Bihar. This was a team project for CS771 (Introduction to Machine Learning, IIT Kanpur).

## Results

Models were trained on data up to August 2024 and validated on September to November 2024.

| Model | RMSE (µg/m³) | MAE (µg/m³) |
|---|---|---|
| Persistence (tomorrow = today) | 32.75 | 17.47 |
| Ridge, 29 basic features | 29.38 | 17.94 |
| Random Forest, 41 features | 38.61 | 20.97 |
| **Ridge, 36 selected features** | **29.08** | **16.82** |

The final model has a lower RMSE than persistence and the basic Ridge model in all three months. Over the basic Ridge model, the gain is small.

| RMSE by month | Persistence | Basic Ridge | Final |
|---|---|---|---|
| September | 23.33 | 20.34 | **20.02** |
| October | 20.22 | 19.36 | **18.10** |
| November | 47.81 | 43.02 | **42.72** |

![Observed, forecast and persistence maps for the most polluted day](figures/most_polluted_day.png)

On the most polluted day, the model gets the general level but smooths out the peaks.

## Method

- **Features:** the last 24 hours, inverse-distance-weighted neighbours, network percentiles, station climatology, trends and smoothed averages. All use only data available at forecast time.
- **Selection:** 8 feature groups were removed one at a time, and 2 groups that hurt validation were dropped.
- **Sensor cleaning:** a separate notebook cleans raw 15-minute data from 76 low-cost sensors in Kanpur.

## Files

- `Bihar_p_1to5.ipynb`: baselines, features, ablation, lead times and maps
- `cs771_mp_1_part_0.ipynb`: Kanpur sensor cleaning and calibration
- `submission/forecast.py`: `forecast(history, issue_time)` returns one forecast per station, in about 1.4 seconds

```bash
pip install -r requirements.txt
```

The course data is not included.

## Limitations

- Features were selected on the same validation period reported above, so these scores are slightly optimistic.
- The basic Ridge model was scored on 90 validation days and the final model on 91, so that comparison isn't exact.
- Errors are much larger in November, when pollution rises sharply.

## Credits

This was a project by a team of four. The course provided the data and the submission checker. Google Antigravity and Gemini were used for coding help, as declared in the course report.
