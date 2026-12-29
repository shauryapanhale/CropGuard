# FruitTrace

**One instrumented tomato, one question. What happened to the fruit during transport?**

FruitTrace builds on the CropGuard prototype. An ESP32 inside a replica tomato will record motion and temperature. After the trip, a laptop will identify candidate events and show when they occurred. The first milestone is a two-minute recording that we can compare with a human event log.

**Working today:** CSV analysis, a synthetic Random Forest baseline, local trip history and a dashboard.  
**Still to build:** ESP32 firmware, enclosure, real sensor dataset and field validation. The second crate sensor, price forecasts and packaging recommendations are outside v1.

## 1. Run the demo before buying hardware

Use Python 3.12 and PowerShell. If you already have the project, open its root folder and skip the first two commands.

~~~powershell
git clone --branch fruittrace-v1 https://github.com/shauryapanhale/CropGuard.git FruitTrace
cd FruitTrace
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src/train_synth_v0.py
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir src --host 127.0.0.1 --port 8000
~~~

Open [the dashboard](http://127.0.0.1:8000/ui/). Upload each file under data/trips separately. Stop the server with Ctrl+C.

| File | Expected with the local baseline | What to notice |
|---|---|---|
| trip_real_bump9.csv | 16.0 / 100 | The known bump has no dedicated class and the model missed it. |
| trip_real_standard3_heat.csv | 47.4 / 100 | 42.8 seconds above 35 °C. The heat ramp is simulated. |
| bad.csv | Rejected | Invalid files should stay out of history. |

Both demo trips use phone motion, generated timestamps and simulated temperatures. Neither is a recording from a tomato. Keep the server local. It has no login.

The training command uses 3,000 bundled synthetic windows and writes models/local_v0.joblib. Run it once per environment and after feature changes. The original model is retained for provenance. Only load model files you built or trust. The optional raw road dataset is unnecessary for the demo. If present, the trainer checks short recordings under data/raw/road_data/Road Data/Road Anomalies/.

## 2. Assemble one USB-powered bench logger

| Part | Quantity | Purpose |
|---|---:|---|
| ESP32-WROOM development board and USB data cable | 1 each | Read sensors and stream diagnostics to the laptop |
| GY-521 MPU6050 | 1 | Three acceleration axes and three rotation axes |
| SHT31 breakout | 1 | Air temperature and optional humidity |
| SPI microSD module and card | 1 each | Save trips offline |
| Breadboards, headers, jumper wires and card reader | 1 set | Prototype and transfer files |

Start with a board-only serial test in PlatformIO using the Arduino framework. Check the actual board pinout and each module’s supply and logic voltages before wiring. Add the motion sensor first, then temperature, then storage. Confirm a stationary acceleration magnitude near 1 g and rotation near zero. Record sensor ranges, orientation and offsets.

Use an inert mock-up to check fit, mass and sensor mounting before choosing a portable power system. Keep the temperature sensor ventilated and away from board heat. Defer the high-range accelerometer until tests show clipping or missed short shocks.

## 3. Record a file the software understands

~~~csv
t,ax,ay,az,gx,gy,gz,temp
0.00,0.01,0.00,1.00,0.00,0.00,0.00,27.0
0.01,0.02,0.00,0.99,0.00,0.00,0.00,27.0
~~~

These two rows illustrate the format. Upload at least 200 rows.

- Start t at zero seconds. Sample motion at 100 Hz, one row every 0.01 s. Two minutes gives 12,000 rows.
- Store acceleration in g including gravity. Use rad/s as the provisional gyro convention and verify the source units before mixing datasets. Convert degrees/s by multiplying by π/180.
- Store temperature in °C. Repeat the last valid slow reading between updates. Save humidity in a separate timestamped file for now.
- Buffer writes. Keep original acquisition timestamps and flag gaps. Never disguise missing samples by renumbering rows. Preserve any high-rate impact measurements separately.

## 4. Compare the first trip with observations

Record a still period, gentle tilt, return to rest and a period of vibration. Have a teammate log start and end times independently. Save a separate label file in data/labeled/ with this format.

~~~csv
trip_id,start_s,end_s,label,notes
bench01,0,15,idle,flat on table
bench01,15,18,tilt,rotated by hand
~~~

Upload only the sensor CSV. Compare each predicted event with the log. Record false alarms and misses. Repeat across different sessions, orientations and handlers. Keep private recordings and labels out of Git.

## 5. Interpret the model honestly

The classifier uses 200-sample windows every 100 samples. It learns six labels from synthetic examples.

| Label | Meaning |
|---|---|
| idle | Stationary |
| normal_road | Ordinary movement |
| rough_road | Sustained vibration |
| hard_brake_turn | Braking or turning, combined |
| drop_impact | Drop-like motion |
| tilt | Orientation change |

The timeline merges overlapping same-label detections at confidence 0.5 or above. Window counts include low-confidence predictions and background classes. Temperature uses separate rules above 35 °C and below 2 °C. The score adds hand-chosen event and exposure points, capped at 100. **It cannot tell us what percentage of tomatoes bruised.**

A local run scored 98.4% on 750 synthetic holdout windows. This measures performance on simulated data only. In the standard phone trip, 47 of 119 windows were labelled rough road. Check false alarms before relying on the output.

## 6. Train and evaluate on real trips

1. Define bump, drop and rolling separately before collecting examples. The baseline cannot distinguish all three.
2. Group recordings by trip or session **before** splitting into training and test data. Overlapping windows from one trip must stay together.
3. Reuse src/features.py. Compare a real-data Random Forest against the synthetic baseline on the same held-out trips.
4. Report per-class precision, recall, F1, confusion matrix, event misses and false alarms per hour. Document sample counts and sensor settings.
5. Only investigate damage prediction after linking recordings to independent real-fruit inspections, including bruise scores after 24 hours.

## Code map and troubleshooting

| Location | Role |
|---|---|
| src/train_synth_v0.py and src/features.py | Train the baseline and compute shared motion features |
| src/analyze_trip.py | Turn a CSV into events and a score |
| src/api.py and web/index.html | Local API, SQLite history and dashboard |
| tests/test_trips.py | Check uploads, stationary features and stored reports |
| data/processed/ and data/trips/ | Bundled training windows and demo inputs |

Run commands from the project root. A 503 usually means the local model needs training. For 422, check the CSV header, missing values, length and timing. For a report without the dashboard, run the following after setup.

~~~powershell
.\.venv\Scripts\python.exe src/analyze_trip.py data/trips/trip_real_bump9.csv
~~~

Reports go in outputs/. History stays in data/cropguard.db. Both are ignored by Git. The original data preparation scripts require external road recordings. Document the dataset source and redistribution terms before publishing any new recordings.
