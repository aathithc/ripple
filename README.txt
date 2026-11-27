Ripple: Visualizing and Simulating Delay Contagion in the U.S. Air Network
Team 253 - CSE 6242 (Aathith Chandrasekaran, Aditya Modi, Nishanth Thummala)

DESCRIPTION
-----------
Ripple measures how flight delays spread from airport to airport across the
U.S. air network and lets a user run "what if" scenarios on an interactive map.

It uses the BTS Reporting Carrier On-Time Performance data for 2023-2024
(13.9M flights) including aircraft tail numbers. The pipeline:
  1. ingests the monthly BTS files into typed Parquet and reports data quality;
  2. rebuilds every aircraft's daily rotation, computes the turnaround buffer
     (scheduled gap minus a learned minimum turn time) and how much inbound
     delay passes to the next departure;
  3. learns a directed propagation graph, edges = (origin, destination, hour
     of day, season), weights = activation probability, pass-through fraction
     and en-route recovery (learned on 2023 only);
  4. ranks airports by expected downstream delay-minutes per hour and season;
  5. simulates delay cascades: an independent-cascade model (Kempe et al.
     2003) extended to pass delay MINUTES along real aircraft schedules and
     buffers, with Monte Carlo late-probabilities and the exact flight chain
     that carried each delay. Ported to JavaScript (< 7 ms per scenario).
The D3.js app has a what-if simulator (click an airport, set delay and time,
watch the cascade animate on an edge-bundled U.S. map), a replay view that
puts a real 2024 disruption day beside the model's prediction, and a trace
of the flights that carried the delay to any late airport.
Experiments (accuracy 1/3/6 h ahead vs. persistence, regression and
Fleurquin-style baselines; replay precision/recall on 8 disruption days;
scalability) write CSV tables and PNG figures to CODE/experiments/results/.
Design decisions and their evidence: DOC/design_notes.md.

INSTALLATION
------------
Requirements: Python 3.10+ (tested with 3.11), a modern browser. Optional:
Node.js 18+ (only for the Python/JavaScript parity and timing tests).
Disk: about 2 GB for the full pipeline (raw zips 0.67 GB, Parquet 0.15 GB,
derived tables 0.56 GB, Python packages 0.6 GB). The demo alone needs ~25 MB.

    python3 -m venv .venv
    source .venv/bin/activate        (Windows: .venv\Scripts\activate)
    pip install -r CODE/requirements.txt

All commands below are run from the repository root.

EXECUTION
---------
A. Demo only (no data download needed). The precomputed app data is
   included in CODE/app/data/, and D3/topojson/the U.S. map are bundled in
   CODE/app/lib/, so the app works offline:

    cd CODE/app
    python -m http.server 8000
    open http://localhost:8000

   What-if tab: choose an airport (or click one), a delay and a start time;
   the cascade animates (use the time slider / play button). Click a late
   airport (map or list) to trace the chain of flights. "Most contagious
   airports" lists the ranking for the chosen hour and season.
   Replay tab: choose a 2024 disruption day; top map = what happened, bottom
   map = the model's prediction from 11:00 ET; click an airport for its
   hourly actual-vs-predicted curve and the aircraft chain behind it.
   Deep links: #airport=ORD, #trace=DEN, #replay=2024-01-15

B. Full pipeline from scratch (download ~35 min - the BTS server is slow -
   then ~3 min of processing on a 10-core laptop):

    python CODE/run_all.py                    (or --skip-download if data/raw/ is filled)

   or step by step:

    python CODE/data/download_bts.py --start 2023-01 --end 2024-12   # data/raw/*.zip
    python CODE/data/build_parquet.py          # data/parquet/ (21 typed columns)
    python CODE/data/download_airports.py      # data/ref/airports.csv (OpenFlights + OurAirports)
    python CODE/data/data_quality.py           # results/data_quality*.csv
    python CODE/pipeline/build_rotations.py    # data/derived/legs, pairs, mtt; carry_validation
    python CODE/pipeline/build_graph.py        # data/derived/edges + graph_<season>.json; app routes
    python CODE/pipeline/bundle_routes.py      # app/data/bundles.json (edge bundling)
    python CODE/simulator/build_days.py        # app/data/days/ (4 seasonal what-if schedules)
    python CODE/pipeline/contagion_rank.py     # results/contagion_rank_*; app/data/rank.json
    python CODE/experiments/mtt_comparison.py  # minimum-turn-time estimator check
    python CODE/experiments/accuracy.py        # 7a accuracy (needs ~1.5 min)
    python CODE/experiments/replay.py          # 7b replay; app/data/replay/
    python CODE/experiments/scalability.py     # 7c scalability (needs Node.js for JS timing)
    python CODE/simulator/test_parity.py       # Python vs JavaScript simulator check (Node.js)

   download_bts.py takes --start/--end, and build_rotations.py takes
   --months YYYY-MM:YYYY-MM for a quick test on a subset. The later steps
   expect the full 2023 (train) + 2024 (held-out test) range; all reported
   results use all 24 months. Data is never committed; data/ is created by
   the scripts.

DEMO VIDEO
----------
[Optional: unlisted YouTube URL of a 1-minute install-and-run demo.]
