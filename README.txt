Ripple: Visualizing and Simulating Delay Contagion in the U.S. Air Network
Team 253 - CSE 6242

DESCRIPTION
-----------
Ripple measures how flight delays spread from airport to airport across the U.S.
air network, using BTS on-time performance records with aircraft tail numbers.
It rebuilds each aircraft's daily rotation, learns a directed propagation graph
from observed delay pass-through, and simulates delay cascades. An interactive
D3.js map lets users inject a delay at an airport and time, watch where it
spreads, compare model predictions to real disruption days, and trace the chain
of flights that carried a delay.

[TODO: update once the final components are complete.]

INSTALLATION
------------
Requirements: Python 3.10+ (tested with 3.11), about 1.5 GB of free disk space, a modern browser.

    python -m venv .venv
    source .venv/bin/activate        (Windows: .venv\Scripts\activate)
    pip install -r CODE/requirements.txt

Get the data (BTS Reporting Carrier On-Time Performance, 1987-present):
https://www.transtats.bts.gov/Tables.asp?QO_VQ=EFD

    python CODE/data/download_bts.py --start 2023-01 --end 2024-12
    python CODE/data/build_parquet.py
    python CODE/data/download_airports.py
    python CODE/data/data_quality.py

Run all commands from the repository root. download_bts.py fetches one zip per
month (24 zips, ~670 MB, ~35 min; the BTS server is slow) to data/raw/.
build_parquet.py writes typed 21-column Parquet files to data/parquet/
(~150 MB, under a minute); data/raw/ can be deleted afterwards.
download_airports.py writes airport coordinates and time zones to
data/ref/airports.csv (OpenFlights, with OurAirports filling 3 newer airports).
data_quality.py writes data-quality counts to CODE/experiments/results/.
The data is not included in this package.

EXECUTION
---------
[TODO: commands for the pipeline, simulator, experiments and app, e.g.]

    python CODE/pipeline/build_rotations.py
    python CODE/pipeline/build_graph.py
    python CODE/experiments/run_all.py
    cd CODE/app && python -m http.server 8000   then open http://localhost:8000

DEMO VIDEO
----------
[Optional: unlisted YouTube URL of a 1-minute install-and-run demo.]
