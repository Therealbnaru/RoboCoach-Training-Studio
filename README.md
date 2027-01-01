# RoboCoach Training Studio

Windows desktop tools for collecting VEX Override replays, reviewing oriented bounding boxes and testing tracking across frames. This repository is separate from the public RoboCoach site.

## Run on Windows

Install Python 3.13 with Tk support, FFmpeg and yt-dlp. Put both executables on PATH for replay downloads. In PowerShell at the repository root, run

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start.cmd
~~~

Setup.cmd optionally adds Desktop and Start menu shortcuts. The original workstation can still use its existing Python environment.

## Review footage

1. Open Replays. The bundled catalog contains 20 competition candidates. A local private/catalog-v4.json overrides the snapshot.
2. Download a match or choose Download all for footage you have permission to use. The queue checks cached clips, runs verified and direct entries first, then attempts the 13 estimates. Stop after current keeps completed clips.
3. Select a saved clip and preview the field, match number and camera. A successful download only verifies decodability and duration.
4. Import the clip to generate V3 proposals. Review every visible pin half according to [LABELING.md](LABELING.md). Placement and scoring are separate decisions.

## Models and experiments

The V3 oriented detector uses 960-pixel inputs and four classes in order — Toggle, PIN, Goals and Matchloader. Video import and Tracks prefer private/runs/allpins-v3/weights/last.onnx and fall back to models/v3/last.onnx. Its SHA-256 is cb8727555d11471806d908bf7735391ffc00d6b96e38a17b9729ad43d62dd108.

The V3 run used 50 epochs, batch size 4 and seed 42. The training metrics in models/v3/results.csv do not establish independent scoring accuracy. V4 training is pending review of new footage.

## Local data and tests

Run `.\.venv\Scripts\python.exe -m unittest discover -q` with a desktop session and FFmpeg. The batch tests simulate network access.

Recordings, extracted frames, review annotations, evaluation reservations, credentials and the Label Studio database stay local. Back up private/ and the original Label Studio workspace separately. Restore the holdout manifests before preparing any training split. Historical audit scripts need their original datasets and Downloads folder. The Label Studio bridge expects the local pilot at port 8080 and the workstation paths in studio.py and pipeline.py. Reproducing allpins_v3.py also requires the original frozen v2 settings, checkpoint, annotations, Ultralytics, PyTorch and CUDA.

Next, verify estimated replay timestamps, audit false positives and tracking on held-out events, then evaluate pin colors, placement and scoring before integration.
