# Ripple — project context for Claude Code

CSE 6242 (Georgia Tech) group project, Team 253: Aathith Chandrasekaran, Aditya Modi, Nishanth Thummala.
Final deliverables are due around Dec 4, 2026.

## What we are building
Ripple measures how flight delays spread between U.S. airports and lets a user run "what if" scenarios
on an interactive map ("ATL is 90 minutes late at 8 a.m. — where does the delay go?").

Data: BTS Reporting Carrier On-Time Performance (~7M flights/year), including aircraft TAIL NUMBERS.
Tools (from the proposal): Python, pandas, DuckDB, NetworkX, D3.js. Everything runs on our laptops.

## Components (from the proposal)
Algorithms
1. Data-driven propagation graph: rebuild each aircraft's daily rotation from tail numbers. For each pair of
   consecutive legs (inbound arrival -> next departure of the same tail), measure how much inbound delay
   passes to the next departure after the turnaround buffer absorbs part of it
   (buffer = scheduled departure of next leg - scheduled arrival of inbound leg - minimum turn time).
   Aggregate by (origin airport, destination airport, hour of day, season) into a directed weighted graph.
2. Time-aware delay cascade: extend the independent cascade model (Kempe et al. 2003) so edges pass
   delay MINUTES, constrained by the real schedule and buffers. Input: shock (airport, delay minutes, time).
   Output: which airports become late and when.
3. Contagion ranking: score airports by expected downstream delay-minutes, by hour of day and season.

Visualization (D3.js, CODE/app)
1. What-if simulator: click an airport, set delay and time, animate the cascade on an edge-bundled U.S. map.
2. Replay vs. prediction: show a real disruption day beside the model's prediction.
3. Explainable spread: click a late airport to trace the chain of flights that carried the delay there.
Propagation weights are precomputed offline so each scenario runs in < 1 s in the browser.

## Experiments promised in the proposal
- Accuracy: mean absolute error of predicted airport delays 1, 3 and 6 hours ahead on held-out months, vs.
  (a) persistence baseline, (b) regression baseline after Rebollo & Balakrishnan 2014, (c) simulation after
  Fleurquin et al. 2013.
- Ground-truth replay: on 5–10 historical disruption days, precision/recall of which airports the cascade marks late.
- Scalability: graph build time vs. number of flights; simulator response time per scenario (target < 1 s).
Every experiment script must write its tables (CSV) and figures (PNG/SVG) to CODE/experiments/results/.

## Repo layout (mirrors the required team253final.zip)
- README.txt        — DESCRIPTION / INSTALLATION / EXECUTION (+ optional demo video URL). Keep it current.
- DOC/              — team253report.pdf and team253poster.pdf go here (exact names; wrong names cost 5%).
- CODE/data/        — download + ingest scripts. Raw data is NEVER committed (see .gitignore).
- CODE/pipeline/    — rotations, propagation graph, contagion ranking.
- CODE/simulator/   — cascade simulator.
- CODE/experiments/ — evaluation scripts and results.
- CODE/app/         — D3 front end and the precomputed JSON it loads.

## Working rules
- Course policy: the team must understand and make the design decisions for data processing and
  visualization. Explain each design choice and what the code does in plain terms as you build it, so every
  member can present the method alone in their poster video.
- Commit after each working step. Keep scripts runnable from the repo root.
- Report data-quality numbers (flights dropped for missing/reused tail numbers, cancellations, diversions);
  they go into the final report.

## Status and decisions (Nov 2026)
All steps run end to end with `python CODE/run_all.py` (~3 min after the download). Every design decision,
the alternatives considered and the evidence/numbers are in DOC/design_notes.md — read it before changing a
method, and update it when you do.
