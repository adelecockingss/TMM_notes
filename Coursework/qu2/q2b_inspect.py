# TMM Coursework Q2(b): inspect the scope of each downloaded GTFS feed
# Run: python q2b_inspect.py      (stop_times.txt files are 0.4-2.5 GB, so a few minutes)
# For each feed in GTFS/ it reports: publisher, files present, agencies, routes by
# mode, stops, trips, stop_times rows, service dates, time of day range, extent,
# and the number of trips running on one sample day. It also maps the stops.

# %% Imports
from pathlib import Path
import datetime as dt
import math
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
GTFS = HERE / "GTFS"
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
SAMPLE_DAY = dt.date(2026, 12, 9)      # a Wednesday inside all three feeds' date ranges

# GTFS route_type -> mode. Basic codes 0-12, extended codes in blocks of 100.
BASIC = {0: "tram", 1: "metro", 2: "rail", 3: "bus", 4: "ferry", 5: "cable tram",
         6: "aerial lift", 7: "funicular", 11: "trolleybus", 12: "monorail"}
EXTENDED = {1: "rail", 2: "coach", 4: "metro", 7: "bus", 8: "trolleybus", 9: "tram",
            10: "ferry", 11: "air", 12: "ferry", 13: "aerial lift", 14: "funicular",
            15: "taxi", 17: "other"}
SPECIAL = {714: "rail replacement bus", 715: "demand-responsive bus", 712: "school bus"}


def mode(rt):
    rt = int(rt)
    return SPECIAL.get(rt) or BASIC.get(rt) or EXTENDED.get(rt // 100, f"other ({rt})")


def read(feed, name, **kw):
    f = feed / name
    return pd.read_csv(f, dtype=str, encoding="utf-8-sig", **kw) if f.exists() else None


def secs(hms):
    """'HH:MM:SS' series -> seconds (GTFS allows HH >= 24 for after midnight)."""
    p = hms.str.split(":", expand=True).astype(float)
    return p[0] * 3600 + p[1] * 60 + p[2]


def services_on(cal, cal_dates, day):
    """service_ids running on `day`: calendar weekday rule, then calendar_dates exceptions."""
    d = day.strftime("%Y%m%d")
    on = set()
    if cal is not None:
        wd = day.strftime("%A").lower()
        ok = (cal[wd] == "1") & (cal.start_date <= d) & (cal.end_date >= d)
        on = set(cal.loc[ok, "service_id"])
    if cal_dates is not None:
        cd = cal_dates[cal_dates.date == d]
        on |= set(cd.loc[cd.exception_type == "1", "service_id"])
        on -= set(cd.loc[cd.exception_type == "2", "service_id"])
    return on


# %% Inspect each feed
summary, stops_by_feed = {}, {}
for feed in sorted(p for p in GTFS.iterdir() if p.is_dir()):
    print(f"\n=== {feed.name}")
    S = {}
    info = read(feed, "feed_info.txt")
    S["publisher"] = info.feed_publisher_name.iloc[0] if info is not None else "(no feed_info.txt)"
    S["files"] = ", ".join(sorted(f.name for f in feed.glob("*.txt")))

    agency = read(feed, "agency.txt")
    S["agencies"] = len(agency)
    S["timezone"] = ", ".join(agency.agency_timezone.dropna().unique())

    routes = read(feed, "routes.txt")
    routes["mode"] = routes.route_type.map(mode)
    S["routes"] = len(routes)

    stops = read(feed, "stops.txt", usecols=lambda c: c in
                 {"stop_id", "stop_lat", "stop_lon", "location_type", "parent_station"})
    stops[["stop_lat", "stop_lon"]] = stops[["stop_lat", "stop_lon"]].astype(float)
    lt = stops.get("location_type", pd.Series("0", index=stops.index)).fillna("0").replace("", "0")
    S["stops (boarding points)"] = int((lt == "0").sum())
    S["stations (parent)"] = int((lt == "1").sum())
    stops_by_feed[feed.name] = stops[lt == "0"]
    q = stops[["stop_lat", "stop_lon"]].quantile([0.001, 0.999])  # ignore stray points
    S["extent lat"] = f"{q.stop_lat.iloc[0]:.2f} to {q.stop_lat.iloc[1]:.2f}"
    S["extent lon"] = f"{q.stop_lon.iloc[0]:.2f} to {q.stop_lon.iloc[1]:.2f}"

    trips = read(feed, "trips.txt", usecols=["route_id", "service_id", "trip_id"])
    S["trips"] = len(trips)

    cal, cal_dates = read(feed, "calendar.txt"), read(feed, "calendar_dates.txt")
    dates = []
    if cal is not None:
        dates += [cal.start_date.min(), cal.end_date.max()]
    if cal_dates is not None:
        dates += [cal_dates.date.min(), cal_dates.date.max()]
    S["service dates"] = f"{min(dates)} to {max(dates)}"
    running = trips[trips.service_id.isin(services_on(cal, cal_dates, SAMPLE_DAY))]
    S[f"trips on {SAMPLE_DAY}"] = len(running)

    # trips and routes by mode (all trips, and trips running on the sample day)
    tm = trips.merge(routes[["route_id", "mode"]], on="route_id", how="left")
    rm = running.merge(routes[["route_id", "mode"]], on="route_id", how="left")
    by_mode = pd.DataFrame({"routes": routes["mode"].value_counts(),
                            "trips": tm["mode"].value_counts(),
                            f"trips {SAMPLE_DAY}": rm["mode"].value_counts()}).fillna(0).astype(int)
    S["by mode"] = by_mode.sort_values("trips", ascending=False)

    # stop_times: stream in chunks, count rows and find the time of day range
    n, tmin, tmax, n_after_midnight = 0, 1e9, -1, 0
    for ch in pd.read_csv(feed / "stop_times.txt", usecols=["departure_time"], dtype=str,
                          encoding="utf-8-sig", chunksize=5_000_000):
        t = secs(ch.departure_time.dropna())
        n += len(ch)
        tmin, tmax = min(tmin, t.min()), max(tmax, t.max())
        n_after_midnight += int((t >= 24 * 3600).sum())
    S["stop_times rows"] = n
    S["departure times"] = f"{int(tmin // 3600):02d}:{int(tmin % 3600 // 60):02d} to " \
                           f"{int(tmax // 3600):02d}:{int(tmax % 3600 // 60):02d}"
    S["calls after 24:00"] = n_after_midnight

    for k, v in S.items():
        print(f"{k}:\n{v}" if k == "by mode" else f"{k}: {v}")
    summary[feed.name] = S


# %% Comparison table (everything except the per-mode breakdown)
table = pd.DataFrame({k: {kk: vv for kk, vv in S.items() if kk != "by mode"}
                      for k, S in summary.items()})
print("\n", table.to_string())
table.to_csv(HERE / "q2b_scope_summary.csv")


# %% Map of the stops in each feed
fig, axes = plt.subplots(1, len(stops_by_feed), figsize=(6 * len(stops_by_feed), 6))
for ax, (name, st) in zip(axes, stops_by_feed.items()):
    ax.scatter(st.stop_lon, st.stop_lat, s=0.3, alpha=0.4, color="tab:blue")
    q = st[["stop_lat", "stop_lon"]].quantile([0.001, 0.999])
    ax.set_xlim(q.stop_lon.iloc[0] - 0.2, q.stop_lon.iloc[1] + 0.2)
    ax.set_ylim(q.stop_lat.iloc[0] - 0.2, q.stop_lat.iloc[1] + 0.2)
    ax.set_aspect(1 / math.cos(math.radians(st.stop_lat.mean())))   # degrees -> equal km
    ax.set_title(f"{name}\n{len(st):,} stops", fontsize=9)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
fig.tight_layout()
fig.savefig(FIG / "q2b_stop_maps.png", dpi=150)
