"""Step 3: learn the delay-propagation graph from TRAIN-year rotations.

Usage (from the repo root, after build_rotations.py):
    python CODE/pipeline/build_graph.py

Edge = (A -> B, local departure hour h at A, season s): delay leaving A at
hour h on an A->B flight, landing at B and passing into the SAME aircraft's
next departure from B. Learned weights per edge (TRAIN months only):

  rec   en-route recovery (min): mean(arrival delay - departure delay) of A->B
        flights that left >= 15 min late. Usually negative (schedule padding).
  p     activation probability (independent-cascade edge probability):
        P(next departure >= 15 min late | carry >= 15 min).
  beta  pass-through fraction: sum(min(obs, carry)) / sum(carry) - the share
        of the buffer model's predicted carry that actually showed up.
  cont  share of A->B flights whose aircraft flies another leg that day.
  w60   expected share of an EXTRA 60-minute departure delay on this edge
        that reaches B's next departure (uses the real buffers, negative
        buffers treated as 0 slack): a single number for drawing and ranking.

Sparse edges are shrunk toward parents (edge -> (B, season) -> season) with a
pseudo-count of K = 20 observations (empirical Bayes).

Outputs
-------
data/derived/edges.parquet           one row per (A, B, h, s) with weights
data/derived/graph_<season>.json     NetworkX node-link graph aggregated over hours
CODE/app/data/airports.json, CODE/app/data/routes.json   for the browser
CODE/experiments/results/edge_weight_summary.csv, top_edges.csv
"""
import json
import sys
import time
from pathlib import Path

import duckdb
import networkx as nx
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import AIRPORTS, APP_DATA, DERIVED, RESULTS, SEASONS, TRAIN  # noqa: E402

K = 20.0


def build_edges(con, pairs: str, legs: str, start: str, end: str) -> pd.DataFrame:
    rng = f"strftime(FlightDate, '%Y-%m') BETWEEN '{start}' AND '{end}'"
    con.execute(f"CREATE OR REPLACE TEMP VIEW P AS SELECT * FROM '{pairs}' WHERE {rng}")
    con.execute(f"CREATE OR REPLACE TEMP VIEW L AS SELECT * FROM '{legs}' WHERE {rng}")
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE e_raw AS
    SELECT prev_origin AS a, airport AS b, in_dep_hour AS h, season AS s,
           count(*) AS n_pairs,
           count(*) FILTER (carry >= 15) AS n15,
           count(*) FILTER (carry >= 15 AND out_dep_delay >= 15) AS k15,
           sum(carry) AS sc, sum(least(obs, carry)) AS sm,
           median(buffer) AS med_buffer
    FROM P GROUP BY ALL;

    CREATE OR REPLACE TEMP TABLE g_s AS            -- season-level parents
    SELECT s, sum(k15) / sum(n15) AS p_g, sum(sm) / sum(sc) AS beta_g,
           sum(sc) / count_if(sc > 0) AS cbar      -- typical carry per edge-pair-set
    FROM e_raw GROUP BY s;

    CREATE OR REPLACE TEMP TABLE b_s AS            -- connection-airport parents
    SELECT r.b, r.s,
           (sum(k15) + {K} * any_value(g.p_g)) / (sum(n15) + {K}) AS p_b,
           (sum(sm) + {K} * any_value(g.cbar) * any_value(g.beta_g))
             / (sum(sc) + {K} * any_value(g.cbar)) AS beta_b
    FROM e_raw r JOIN g_s g USING (s) GROUP BY r.b, r.s;

    CREATE OR REPLACE TEMP TABLE days AS
    SELECT season AS s, count(DISTINCT FlightDate) AS ndays FROM L GROUP BY 1;

    CREATE OR REPLACE TEMP TABLE fl AS
    SELECT origin AS a, dest AS b, dep_hour_local AS h, season AS s, count(*) AS n_flights
    FROM L GROUP BY ALL;

    CREATE OR REPLACE TEMP TABLE rec_g AS
    SELECT season AS s, avg(arr_delay - dep_delay) AS rec_g
    FROM L WHERE dep_delay >= 15 GROUP BY 1;

    CREATE OR REPLACE TEMP TABLE rec_e AS
    SELECT origin AS a, dest AS b, season AS s,
           count(*) AS n_rec, sum(arr_delay - dep_delay) AS sum_rec
    FROM L WHERE dep_delay >= 15 GROUP BY ALL;

    CREATE OR REPLACE TEMP TABLE edges AS
    SELECT fl.a, fl.b, fl.h, fl.s, fl.n_flights,
           fl.n_flights / d.ndays AS flights_per_day,
           coalesce(r.n_pairs, 0) AS n_pairs,
           coalesce(r.n_pairs, 0) / fl.n_flights AS cont,
           (coalesce(r.k15, 0) + {K} * coalesce(bs.p_b, g.p_g)) / (coalesce(r.n15, 0) + {K}) AS p,
           (coalesce(r.sm, 0) + {K} * g.cbar * coalesce(bs.beta_b, g.beta_g))
             / (coalesce(r.sc, 0) + {K} * g.cbar) AS beta,
           (coalesce(re.sum_rec, 0) + {K} * rg.rec_g) / (coalesce(re.n_rec, 0) + {K}) AS rec,
           r.med_buffer
    FROM fl
    JOIN days d USING (s)
    JOIN g_s g USING (s)
    JOIN rec_g rg USING (s)
    LEFT JOIN e_raw r USING (a, b, h, s)
    LEFT JOIN b_s bs USING (b, s)
    LEFT JOIN rec_e re USING (a, b, s);

    -- w60: mean over this edge's real connections of the expected carried
    -- minutes of a 60-min departure delay, times the continuation share.
    CREATE OR REPLACE TEMP TABLE w AS
    SELECT e.a, e.b, e.h, e.s,
           avg(e.p * e.beta * greatest(0, 60 + e.rec - greatest(0, P.buffer))) AS m60
    FROM edges e JOIN P ON P.prev_origin = e.a AND P.airport = e.b
                       AND P.in_dep_hour = e.h AND P.season = e.s
    GROUP BY ALL;
    """)
    return con.execute("""
        SELECT e.*, coalesce(w.m60, 0) * e.cont / 60 AS w60
        FROM edges e LEFT JOIN w USING (a, b, h, s)
        ORDER BY a, b, s, h""").df()


def to_networkx(edges: pd.DataFrame, airports: pd.DataFrame, season: str) -> nx.DiGraph:
    """Season graph aggregated over hours: edge weight = flight-weighted mean w60."""
    g = nx.DiGraph(season=season)
    for r in airports.itertuples():
        g.add_node(r.code, name=r.name, lat=r.lat, lon=r.lon)
    e = edges[edges.s == season].copy()
    e["fw"] = e.w60 * e.flights_per_day
    agg = e.groupby(["a", "b"]).agg(flights_per_day=("flights_per_day", "sum"),
                                    fw=("fw", "sum"), p=("p", "mean"),
                                    beta=("beta", "mean"), rec=("rec", "mean")).reset_index()
    agg["w60"] = agg.fw / agg.flights_per_day
    for r in agg.itertuples():
        g.add_edge(r.a, r.b, flights_per_day=r.flights_per_day, w60=r.w60,
                   p=r.p, beta=r.beta, rec=r.rec,
                   # expected minutes passed per day per minute of delay
                   weight=r.w60 * r.flights_per_day)
    return g


def main() -> None:
    t0 = time.time()
    con = duckdb.connect()
    edges = build_edges(con, (DERIVED / "pairs.parquet").as_posix(),
                        (DERIVED / "legs.parquet").as_posix(), *TRAIN)
    edges.to_parquet(DERIVED / "edges.parquet", index=False)
    print(f"edges (A,B,hour,season): {len(edges):,}  built in {time.time() - t0:.1f} s")

    airports = pd.read_csv(AIRPORTS)
    used = set(edges.a) | set(edges.b)
    airports = airports[airports.code.isin(used)].sort_values("code").reset_index(drop=True)

    APP_DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    routes = {}
    summary = []
    for s in SEASONS:
        g = to_networkx(edges, airports, s)
        with open(DERIVED / f"graph_{s}.json", "w") as f:
            json.dump(nx.node_link_data(g, edges="links"), f)
        strength = dict(g.out_degree(weight="weight"))
        top = sorted(strength.items(), key=lambda kv: -kv[1])[:5]
        print(f"{s:6s}: {g.number_of_nodes()} airports, {g.number_of_edges()} routes; "
              f"top out-strength {[(k, round(v, 1)) for k, v in top]}")
        for a, b, d in g.edges(data=True):
            routes.setdefault((a, b), {})[s] = [round(d["flights_per_day"], 2), round(d["w60"], 3)]
        es = edges[edges.s == s]
        for col in ("p", "beta", "rec", "cont", "w60"):
            q = es[col].quantile([0.1, 0.5, 0.9])
            wmean = (es[col] * es.n_flights).sum() / es.n_flights.sum()
            summary.append({"season": s, "weight": col, "flight_weighted_mean": round(wmean, 4),
                            "p10": round(q[0.1], 4), "median": round(q[0.5], 4), "p90": round(q[0.9], 4)})
    pd.DataFrame(summary).to_csv(RESULTS / "edge_weight_summary.csv", index=False)
    (edges[edges.n_pairs >= 50].round(4).sort_values(["w60", "a", "b", "h"], ascending=[False, True, True, True])
     .head(30).to_csv(RESULTS / "top_edges.csv", index=False))

    with open(APP_DATA / "airports.json", "w") as f:
        json.dump([{"code": r.code, "name": r.name, "city": r.city,
                    "lat": round(r.lat, 4), "lon": round(r.lon, 4)} for r in airports.itertuples()], f)
    with open(APP_DATA / "routes.json", "w") as f:
        json.dump([{"a": a, "b": b, "s": v} for (a, b), v in sorted(routes.items())], f, separators=(",", ":"))
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"total {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
