# Q6 Practitioner studies: evacuation of the Ada Lovelace Building (draft answer)

Building: Ada Lovelace Building, Tankard's Close, Bristol BS8 1TW, home of Engineering Mathematics. The floor plan is the University of Bristol Estates drawing *"Fire Zones Master, MATHS BUILDING PRECINCT"* (drawing PMATHS_ALL FLOORS_FZ_E01, Feb 2016, 1:500 @ A3).

All code and figures are in `Coursework/qu6/`. Every number below comes from those scripts (random seeds are recorded). Anything **guessed rather than measured is marked "(guess)"**.

> **Length.** This is the full working version. It is longer than the 5-page limit because it records every decision. To submit, keep the summary, the tables and the figures, and cut the explanation bullets.

---

## Summary in plain words

- **What was built.** A network of the escape routes on the reception floor (the "upper ground" floor of the drawing) and the first floor. It has 85 nodes (rooms, doors, junctions, stairs, exits), 86 edges (corridors, stairs, room walks) and 8 final exits. It was drawn by hand from the scanned fire-zone plan.
- **How many people.** With every room full to its furnished capacity, the two floors hold about **556 people** (197 downstairs, 359 upstairs). The building-regulations design maximum is about **929**.
- **The model.** An event-driven, agent-based simulation, adapted from the HyDEFS network model (Klamroth et al. 2020). Each person is an agent with their own reaction time and walking speed. Doors have a maximum flow rate, so queues form at doors, and people slow down in crowded corridors.
- **The checks.** The simulation reproduces the analytical answers exactly: one room with one door, and the paper's own two-door test case (optimum split 0.6, 81 s).
- **Main result (RSET).** RSET is the time from the alarm until the last person is out. At the full-seat occupancy it is a **median of 160 s, with a 95th percentile of about 200 s (3.3 min)**. At the building-regulations maximum occupancy the 95th percentile is about **330 s (5.5 min)**.
- **What drives it.** About 115 s of the 160 s is **pre-movement time**: people finishing what they are doing before they start to leave. Queues at a few single doors (SM1's rear door, SM3, the zone-12 corridor) add 30–50 s. Walking adds about 20 s.
- **Biggest uncertainties.** (1) Pre-movement time: if people are slow to react, RSET rises to about 500 s. (2) Which doors really are final exits, and how wide they are. The scan resolution is 13 cm per pixel, so no door width could be measured. (3) Route choice: if half the occupants head for the main entrance they know, RSET rises from 160 s to 245 s.
- **Missing safety check.** The safety margin also needs ASET (Available Safe Egress Time: how long conditions stay survivable), which needs a fire/smoke model. ASET was not computed here, so the answer gives RSET and a framework for the comparison.

---

## (a) Network of evacuation routes

### a1. Which building, which floors, and why

- **The plan is the right building.** The drawing is titled "Maths Building Precinct". The School of Mathematics moved out to the refurbished Fry Building (2019/20), and Engineering Mathematics moved into the renamed **Ada Lovelace Building** in 2020 (UoB Science & Engineering blog, 8 Oct 2020). The building's teaching rooms keep the old "SM" (School of Mathematics) names, SM1–SM4. *No source states "renamed from the Maths building" in so many words; this is an inference from those facts.*

- The drawing shows LOWER GROUND, UPPER GROUND, FIRST, SECOND, THIRD and FOURTH floors.
- **Assumption A1: "ground (reception level)" = the UPPER GROUND floor of the drawing.** Reasons:
  - the University room pages say *"on entering through the main doors [University Walk], follow the stairs up to the seating area on the 1st floor"*. So the main entrance and reception are one storey below the first floor, i.e. the upper ground floor;
  - the upper ground plan has the double entrance doors at the top of the external steps from University Walk, with the reception lobby and main stair behind them;
  - the lower ground floor has no main entrance on the plan and is partly under the slope.
  - **Alternative:** if the marker counts the LOWER GROUND as "ground", that floor would need adding. The method is unchanged.
- The **first floor** is the drawing's FIRST FLOOR. The University pages place **SM1 (96 seats), SM2 (76), SM3 (40) and SM4 (32)** on it.
- The building is set into a hillside: the rear (Tankard's Close side) is at first-floor level. That is why the first floor has its own doors straight to the outside. It matches the room pages' note that SM3/SM4 are *"wheelchair accessible from the rear of the building"*.

### a2. How the data were obtained

- **Plan.** The scanned PNG was upside down, so it was rotated by 180° (`floor_plan_rotated.png`). Each floor was cropped to its own image (`plan_upper_ground_floor.png`, `plan_first_floor.png`).
- **Scale (pixels per metre).** Worked out two independent ways:
  - the scan's 96 dpi metadata gives 3.78 px per paper-mm. 1617 px is therefore 428 mm, i.e. a whole A3 sheet (420 mm) plus a scanner margin;
  - the drawing border is 1545 px wide. A standard A3 border is 410 mm, giving 3.77 px/mm;
  - at 1:500, 1 m = 2 mm on paper, so **7.55 px = 1 m (one pixel ≈ 13 cm)**;
  - sanity check: the office tower is 92 px = 12.2 m wide, which fits two 5 m office rows plus a 2 m corridor.
- **Node positions.** Picked by hand on a zoomed image with a 10-px grid. They are stored as pixel coordinates in `data/nodes_upper_ground.csv` and `data/nodes_first.csv`. They are drawn back over the plan to check they sit on the corridors and doors (`figures/q6a_network_upper_ground.png`, `figures/q6a_network_first.png`).
- **Room sizes.** Each room's outline was taken as a rectangle in pixels, then converted to m².
- **Matching the two floors.** The lift shaft sits 177 px from the left edge of the building on both plans. That fixes how the floors line up, and shows that the first-floor main stair stands directly above the pink stair next to reception.
- **Seat counts.** From the University's central-teaching-space pages (SM1–SM4).
- **Room identities.** Inferred from the directions on those pages and checked against the areas: SM1 is 111 m² for 96 seats, SM2 is 91 m² for 76 seats (about 1.2 m² per seat in both). SM3 and SM4 come out at about 1.8 m² per seat.
- **Door widths.** **All guessed**, because a 0.9 m door is only about 7 px wide on the scan. A single leaf was taken as 0.9–1.0 m and a double door as 1.5–1.8 m. The two doors described as "single" and "power assisted" on the room pages were treated as single doors.

### a3. What the network contains

- **Node types** (colours in the figures):

| Type | What it is | How many | What it carries |
|---|---|---|---|
| room (start) | where people begin, placed at the room centre | 23 | area, occupancy (central / upper), room outline |
| door | an internal door, i.e. a flow limit | 31 | clear width, capacity (persons/s) |
| junction | where routes merge or split | 21 | nothing (no limit) |
| stair | head or foot of the main stair | 2 | width; the head carries the stair flow limit |
| exit | final exit to open air | 8 | width, capacity |

- **Edge types:** 28 room walks (seat to door), 17 corridors, 15 lobby links, 21 short "landings" (door frame to corridor), 3 external (terrace), 2 stairs. 86 edges in total.
- **Edge data:** length (m), clear width (m), effective width, flow limit (persons/s) and storage (how many people fit). These are the things that set how long an edge takes to cross. See `data/edges.csv`.
- **The inter-floor link:** one open main stair, from the first-floor seating area down to reception. Its length is 9.9 m along the line of travel, its width 1.5 m (guess), and its flow limit 1.21 persons/s. See `figures/q6a_network_combined.png`.

### a4. Key terms used for the edges

- **Specific flow, Fs:** people per second per metre of width that can pass a door or corridor. It is the course's "flow per unit width" from the fundamental diagram.
- **Effective width:** clear width minus a "boundary layer" people do not use (SFPE Handbook). That is 0.15 m each side for doors and stairs and 0.20 m each side for corridors.
- **Flow limit (capacity), c:**

  c = Fs × (w − 2b)

  - c = maximum persons per second;
  - Fs = specific flow: doors 1.32, corridors 1.30, stairs 1.01 persons/(m·s) (SFPE Handbook, 5th ed.);
  - w = clear width (m);
  - b = boundary layer (m).
- Example: a 1.0 m door gives c = 1.32 × 0.70 = 0.92 persons/s, i.e. 100 people take about 108 s.

### a5. Final exits

| Exit | Floor | Where | Width (guess) | Capacity (p/s) |
|---|---|---|---|---|
| U_X_MAIN | UG | main entrance, University Walk | 1.8 m double | 1.98 |
| U_X_N | UG | north door from the common room / foyer (zone 3) | 1.2 m | 1.19 |
| U_X_SW | UG | south end of the zone-5 corridor | 1.0 m | 0.92 |
| F_X_W16 | FF | north end of the zone-16 corridor (outside SM1/SM2) | 1.6 m double | 1.72 |
| F_X_E12N | FF | north end of the zone-12 corridor (marked double door) | 1.6 m double | 1.72 |
| F_X_SW | FF | outer door of the tower stair well (zone 14) | 1.0 m | 0.92 |
| F_X_S | FF | foot of SM1's external stair (south side) | 0.9 m door + 1.2 m stair | 0.79 at the door |
| F_X_TER | FF | steps off the west terrace (tower room W1 only) | 1.5 m | 1.58 |

- The first-floor doors open onto ground at the rear (hillside). Treating them as final exits is **assumption A6**; it needs checking on site.

### a6. Occupancy of start nodes (maximal occupancy)

- **Two estimates per room:**
  - **central** = every room full to its *furnished* capacity: the published seat count plus one lecturer where it is known; otherwise a typical furnished density;
  - **upper** = the *regulatory design maximum*, from the floor-space factors of Approved Document B (ADB) Vol. 2, Table D1. ADB says fixed-seat lecture theatres use the number of seats, so those stay at their seat count.
- **Floor-space factor** = m² of floor per person.

| Room use | Central (m²/person) | Upper (m²/person) | Source |
|---|---|---|---|
| lecture theatre (fixed seats) | seats + 1 | seats + 1 | University room pages; ADB |
| listed teaching room (SM3, SM4) | seats + 1 | 1.0 | room pages; ADB "meeting / committee room" |
| other teaching room / lab (use unknown) | 2.0 | 1.0 | 2.0 matches SM3/SM4's own seat density; ADB 1.0 |
| common room / seating area | 2.0 (guess 20 for the 1st-floor seating area) | 1.0 | ADB "common room, lounge" |
| office | 6.0 | 5.0 | ADB / BS 9999 |
| reception lobby | 5 people (guess) | 20 (guess) | transient waiting area |
| toilets, stores, plant | 0 | 0 | ADB: not counted separately |

- **Results** (`data/nodes.csv`):

| Start node | Area m² | Central | Upper |
|---|---|---|---|
| UG teaching R1 / R2 (zone 5) | 55 / 65 | 28 / 33 | 56 / 65 |
| UG teaching E1 / E2 (zone 4) | 100 / 67 | 50 / 34 | 100 / 68 |
| UG common room / foyer (zone 3) | 66 | 34 | 67 |
| UG offices (3 nodes), reception office, lobby | 95 | 18 | 36 |
| **Upper ground total** | | **197** | **392** |
| FF SM1 / SM2 lecture theatres | 111 / 91 | 97 / 77 | 97 / 77 |
| FF SM3 / SM4 teaching rooms | 74 / 55 | 41 / 33 | 75 / 55 |
| FF open study / lab R12c | 114 | 58 | 115 |
| FF seating area, staff room, office | 63 | 27 | 54 |
| FF tower offices (6 nodes) | 135 | 26 | 64 |
| **First floor total** | | **359** | **537** |
| **Both floors** | | **556** | **929** |

### a7. Assumptions and simplifications (numbered, with justification and likely effect)

1. **Reception level = upper ground floor.** *Why:* main doors, reception and the "stairs up to the 1st floor" sit there. *Effect:* defines the whole problem; the alternative is noted in a1.
2. **Only the two floors are evacuated; the lower ground and floors 2–4 are ignored.** *Why:* the brief asks for these two floors. *Effect:* in a real alarm everyone leaves together. People from floors 2–4 coming down stair well 14 would share exit F_X_SW, so this was tested as a scenario (+90 people), which adds about 50 s.
3. **Rooms are single nodes.** Each person walks in a straight line from a random point in the room to the door, × 1.2 to allow for desks and seat rows (guess). *Why:* the plan does not show furniture. *Effect:* small. Room walks are under 15 m (about 10 s); the queue at the door dominates.
4. **Doors are flow limits (FIFO servers) with SFPE specific flows.** FIFO means first in, first out. *Why:* this is the standard hydraulic engineering model and it matches lab measurements (Lab 4 notes: 1.3–1.9 persons/(m·s)). *Effect:* the SFPE value is at the low end, which is conservative. Sensitivity to ×0.75 and ×1.4 was tested.
5. **All door and stair widths are guesses** (scan resolution 0.13 m/px). *Effect:* capacity scales directly with width, so this matters for the doors that act as bottlenecks (SM1 rear door, SM3, zone-12 north). **Measure on site.**
6. **First-floor doors to the rear (north/west) are final exits to a safe place.** *Why:* the hillside site puts the first floor at ground level at the rear, and the room pages mention rear access. *Effect:* large. If these lead into an enclosed yard, the first floor depends on the main stair and RSET rises a lot (see the blocked-exit runs).
7. **SM1 has a second exit to an external stair on its south side.** *Why:* a stair is drawn against SM1's south wall, and ADB requires two exits for rooms of more than 60 people. *Effect:* 70 people use it, so it is the busiest single queue.
8. **The glass-tower stair (zone 13) is not reachable from the first floor.** *Why:* on the first-floor plan it is drawn only as an outline, not coloured as part of the building. *Effect:* none for these floors.
9. **The second stair beside the lift on the upper ground (light blue) only links to the lower ground.** *Why:* it does not line up with any stair on the first-floor plan. *Effect:* if it does reach the first floor, there is a second stair, which would make the result conservative.
10. **The lift is not used.** *Why:* standard practice unless it is an evacuation lift. *Effect:* wheelchair users would wait in a refuge for assisted evacuation; that is outside RSET for able-bodied occupants and is noted as a limitation.
11. **Rooms are not escape routes for other people.** Agents may not cut through another room (e.g. tower room W1 to the terrace). *Why:* ADB "inner room" rules. *Effect:* the terrace exit is used only by W1's occupants.
12. **Toilets, stores and plant rooms are excluded as start nodes.** *Why:* ADB counts their users in the main rooms. *Effect:* none.
13. **The storey height is 3.8 m (guess).** Lecture-theatre floors are tall. This gives a 9.9 m main stair travel distance. *Effect:* small (about 3 s).
14. **The main stair is an open stair, not a protected stair.** *Why:* it rises straight out of reception, and the room pages describe it as the route people use. *Effect:* ADB would not count it as a protected escape stair. In the model it is just a slow, flow-limited route.
15. **Occupancy is the maximum** (all rooms full at once). *Why:* the brief asks for it. *Effect:* realistic daytime use is lower, so RSET is conservative.

### a8. Check against building regulations (beyond the course)

- **Travel distance** = the walking distance from the far corner of a room to the nearest final exit (`data/travel_distances.csv`).
- The worst case is 32 m (UG teaching room E1). Next are U_E2 at 29.5 m and tower office NE at 29.3 m.
- All are inside ADB's 45 m limit for "escape in more than one direction" (education/office).
- The dead-end of the tower corridor is only about 20 m and has stair well 14 at its end.

---

## (b) Simulation model

### b1. The model in the paper (Klamroth, Lang, Seyfried & Stiglmayr 2020, *Collective Dynamics* 5, A24)

- The paper was downloaded and read in full (`collective-dynamics.eu`, article A24).
- **Name:** HyDEFS, "Hybrid Density-dependent Event-driven Flow Simulation".
- **Network:** a directed graph G = (V, E). People enter at source nodes and leave at exit nodes.
- **Groups:** HyDEFS moves *groups* of q persons. q need not be a whole number.
- **Event:** ε = (t_arr, q_arr, v_cur, e_in), meaning "a group of q_arr people arrives at node v_cur at time t_arr, coming along edge e_in".
- **Event schedule:** all known events are kept in a **priority queue** ordered by time. The earliest event is always processed next. Nothing is computed between events, which is what "event-driven" means.
- **Update rule when a group reaches a node:**
  - reduce load(e_in) by q;
  - if the node is an exit, record the time and stop;
  - otherwise split the group over the outgoing edges with **fixed probabilities** prob(e);
  - on each outgoing edge e: increase load(e) by the share q·prob(e);
  - compute the density ρ = load(e)/len(e);
  - set the speed v = f_e(ρ);
  - schedule the arrival at the far end at t + len(e)/v.
- **Speed functions:** f1 (piecewise linear), f2 (smooth) and f3 (inversely proportional to density above ρ1). A door is a 1 m edge with f3(1, c, 2c), which lets about c persons/s through.
- **Tests in the paper:**
  - one room with two doors at 10 m and 20 m: the optimal split is 60/40, giving t_max = 81 s;
  - a version with an extra congestible corridor, where the best average time and the best maximum time are no longer reached by the same split.

### b2. My adaptation: kept, changed, added

| | HyDEFS (paper) | This model | Why |
|---|---|---|---|
| time | event-driven priority queue | **kept** (Python `heapq`) | it is the core of the paper |
| who moves | fractional groups q | **individual agents** (q = 1) | so each person can have their own reaction time, speed and route |
| edge speed | f_e(ρ), frozen on entry | **kept**, using the **Weidmann fundamental diagram** | the course's speed–density relation |
| density | persons per metre | **persons per m²** (load / (length × width)) | corridors differ in width |
| doors | 1 m edge with f3 | **flow-limited node (FIFO queue)**, c = Fs × effective width | exact capacity and visible queues; both versions tested in V1 |
| routes | fixed split probabilities | **per-agent choice**: shortest / familiar / queue-aware | people choose, they do not split |
| start | groups enter at given times | **pre-movement time** for each person, correlated within a room | the biggest part of RSET |
| crowding | unlimited edge load | **storage limit** 4 persons/m²; a full corridor blocks the door behind it ("spill-back") | queues can back up through doors |

- **Fundamental diagram (FD):** the relation between how crowded a walkway is and how fast people walk on it. Weidmann's version:

  v(ρ) = v0 · [1 − exp(−γ (1/ρ − 1/ρ_max))]

  - v = walking speed (m/s);
  - v0 = the person's own free (uncrowded) speed;
  - ρ = density on the edge (persons/m²);
  - γ = 1.913 (shape constant);
  - ρ_max = 5.4 persons/m² (jam density, where walking stops).
- **On stairs** the speed is multiplied by 0.71. That is SFPE's 0.95 m/s free speed on a 7/11 stair divided by 1.34 m/s.

### b3. Why a heapq event loop rather than Mesa

- Mesa (v2.2) moves every agent forward in **fixed time steps**.
- HyDEFS is **continuous-time and event-driven**: a person crossing a 10 m corridor is one event, not 100 time steps.
- A `heapq` priority queue *is* the paper's "event point schedule", so it is the faithful choice. It is also fast: one run of 556 agents is about 4,000 events and takes about 0.07 s, which makes 1,600 Monte Carlo runs practical.
- The model is still agent-based: every person is an `Agent` object with their own state.

### b4. Agents and their attributes

- **Free walking speed** v0 ~ Normal(1.34, 0.26) m/s, truncated to [0.5, 2.0] m/s (Weidmann 1993).
- **Pre-movement time:** the time from hearing the alarm to starting to move (finishing a sentence, packing a bag, the lecturer deciding to leave).
  - Distribution: lognormal, with 1st percentile 30 s and 99th percentile 120 s;
  - this is a PD 7974-6 style "awake and familiar, managed" occupancy (guess within the PD 7974-6 ranges; check the exact table);
  - **room correlation 0.5:** half of the spread is shared by everyone in the room, because a lecture theatre tends to leave together when the lecturer says so (Purser; "group" behaviour). This is a guess, and it is tested.
- **Start position:** a random point in the room. The seat-to-door distance is personal.
- **Route choice:**
  - **shortest** (base case): the nearest exit by walking distance, chosen at the start;
  - **familiar:** with probability 0.5 the person heads for the main entrance they came in by (affiliation, Sime 1985); otherwise shortest;
  - **quickest:** at every junction the person re-picks the exit with the lowest (walking time + queue length/door capacity), switching only if it is at least 10% better (to avoid flip-flopping).

### b5. The event-driven code (the part to show in the answer)

The full file is `q6b_evacuation_abm.py`. The annotated main loop:

```python
def run(self, t_max=3600.0):
    for ag in self.A:                                   # initial events: each pre-movement ends
        self.push(ag.t_pre, "START", ag)
    while self.ev:
        t, _, kind, obj = heapq.heappop(self.ev)        # earliest event first (HyDEFS schedule)
        if kind == "START":                             # agent picks a door + exit, walks seat -> door
            ag = obj
            if not ag.route:
                ag.route = self.R.initial_route(ag, self, self.rng)
            self.try_enter(t, ag)                       # speed fixed on entry: v = v0*f(rho)
        elif kind == "ENTER":                           # retry after being blocked by a full edge
            if not self.try_enter(t, obj):
                self.wait[edge_of(obj)].rotate(1)       # keep its place at the front
        elif kind == "ARRIVE":                          # agent reaches node n
            ag = obj; n = ag.route[ag.i]
            self.load[e_in] -= 1                        # HyDEFS: reduce load(e_in)
            self.release(t, e_in)                       # let a waiting agent/door onto e_in
            if quickest and node is a junction:
                self.R.maybe_reroute(ag, self, n)       # route decision at junctions
            if self.cap[n] is None:                     # junction: no flow limit
                exit if n is the last node else self.try_enter(t, ag)
            else:                                       # door / exit / stair head: join FIFO queue
                self.queue[n].append(ag)
                if server idle and not blocked:
                    self.push(max(t, self.free_at[n]), "SERVE", n)
        elif kind == "SERVE":                           # flow-limited node lets ONE person through
            ag = self.queue[n][0]
            if n is ag's final exit:   record t_exit (agent safe)
            elif next edge is full:    block the door until space frees (spill-back); continue
            else:                      pop ag and try_enter(t, ag) on the next edge
            self.free_at[n] = t + 1.0 / self.cap[n]     # headway 1/c  ->  flow <= c persons/s
            if self.queue[n]:
                self.push(self.free_at[n], "SERVE", n)
```

- `try_enter`:
  - adds the agent to the edge's load;
  - computes the density ρ = load/(length × width);
  - sets the speed from the Weidmann FD (× 0.71 on stairs);
  - schedules `ARRIVE` at t + length/speed;
  - if the edge is already at its storage limit (4 persons/m²), the agent waits in that edge's FIFO waiting list instead.

### b6. Validation tests (`figures/q6b_validation.png`)

- **V1: one room, one door.** 100 people start together 10 m from a 1.0 m door.
  - Analytical answer: last person out at T = L/v + (N − 1)/c = 10/1.34 + 99/0.924 = **114.6 s**;
  - this model: **114.6 s** (exact);
  - the paper's own door-as-edge method, f3(1, c, 2c): 115.7 s (within 1%). It confirms that both ways of modelling a door give the same throughput.
- **V2: the paper's simple scenario** (Klamroth et al. Sec. 3). 100 people arrive over 10 s; two doors at 10 m and 20 m; speed 1 m/s; door 1 capacity c1 = 1.
  - c2 = 1: simulated optimum p1 = **0.60**, t_max = **80.1 s**. Paper: 0.6 and 81 s;
  - c2 = 3: simulated optimum p1 = **0.40**, t_max = **60.7 s**. Paper: 0.4 and 61 s;
  - the whole t_max(p1) and t_avg(p1) curves sit on the paper's analytical formulas (eq. 1). The small 1 s gap comes from whole people versus the paper's continuous flow.
- **Conclusion:** the engine reproduces both a textbook queue and the published model.

### b7. Critical discussion of the simulation's simplifications

- **Speed frozen on entry (from HyDEFS).** Someone who enters an empty corridor just before a crowd keeps their fast speed, and people can overtake. It is acceptable for short edges (under 10 m here). Long edges could be split, as the paper does with its sub-edges e7A–E.
- **No counter-flow or merging priority.** Merges are first come, first served. In reality the flows from a corridor and a stair merge in roughly fixed proportions (Galea's merging studies).
- **Doors are deterministic servers** (exactly 1/c seconds apart). Real door flow is noisy, and at high pressure "faster is slower" clogging can happen (Helbing). Lab 4's social-force model would show this; the network model cannot.
- **Rooms are only walk times.** Congestion in aisles and stepped seating inside the lecture theatres is ignored, and is only partly covered by the 1.2 detour factor.
- **Route choice is a rule, not observed behaviour.** The three rules bracket the plausible range. The familiar rule shows route choice matters a lot (+85 s).
- **No smoke.** The fire does not slow people or block exits, except in the blocked-exit scenarios. A coupled model (e.g. FDS+Evac) would be needed for that.
- **Homogeneous, able-bodied population.** No mobility-impaired occupants, groups waiting for friends, or people going back for belongings. These would lengthen the tail.
- **Network geometry is hand-digitised** from a 2016 fire-zone drawing at 0.13 m/px, and rooms may have changed since the 2020 refurbishment.

---

## (c) Required Safe Egress Time (RSET)

### c1. What RSET is

- **RSET** = the time from the start of the fire until everyone has reached a place of safety. **ASET** = the time until conditions become untenable (smoke, heat). A design is acceptable if ASET > RSET plus a safety margin (BS 7974 / PD 7974-6).
- The components:

  RSET = Δt_det + Δt_a + Δt_pre + Δt_trav

  - Δt_det = time for the fire to be detected;
  - Δt_a = time from detection to the alarm sounding;
  - Δt_pre = pre-movement time (from the alarm to starting to move);
  - Δt_trav = travel time, i.e. walking plus queuing at doors and stairs.
- **The brief starts the clock when the alarm sounds**, so the headline answer uses Δt_det + Δt_a = 0. A full-timeline figure with 60 s for detection and alarm (guess, for an automatic system) is also given.

### c2. Monte Carlo set-up

- **Monte Carlo** = run the random simulation many times and look at the spread of results.
- The base case has 300 replications; each sensitivity scenario has 100.
- Seeds: replication k uses seed 20261206 + k (recorded in `data/mc_runs.csv`).
- In each run, the random parts are: everyone's speed, pre-movement time, seat position, and (for the familiar rule) route.
- RSET for one run = the time the last person reaches a final exit.

### c3. Results, base case (central occupancy, 556 people)

| Quantity | Seconds |
|---|---|
| RSET from alarm: median | **160** |
| RSET from alarm: 95th percentile | **198** |
| RSET from alarm: worst of 300 runs | 232 |
| of which: pre-movement of the 99th-percentile person (median) | 114 |
| of which: movement after that person starts (median) | 46 |
| time for 95% of occupants to get out (median) | 129 |
| RSET including 60 s detection + alarm (95th pct) | 258 |

- **Evacuation curve:** `figures/q6c_evacuation_curves.png`. The first people are out at about 35 s. The curve is steepest at 60–120 s (about 6 people/s across all exits) and flattens as the last slow reactors leave.
- **Upstairs vs downstairs:** the last person on the upper ground is out at about 142 s; on the first floor at about 156 s.
- **Queues:** `figures/q6c_queues.png`. The longest is at **SM1's rear door to the external stair** (median peak about 30 people, 0.79 p/s), then the zone-16 north exit (about 19), SM2's door, the UG south door and the zone-12 north exit (about 10–12 each).
- **Where people go:** `figures/q6c_edge_utilisation.png` (line width = number of users, colour = peak density) and `figures/q6c_exit_usage.png`.

| Exit | Mean users per run (base) |
|---|---|
| F_X_E12N (zone 12 north) | 139 |
| F_X_W16 (zone 16 north) | 124 |
| U_X_MAIN (main entrance) | 103 |
| F_X_S (SM1 external stair) | 70 |
| U_X_SW (UG south) | 61 |
| U_X_N (foyer north) | 33 |
| F_X_SW (stair well 14) | 19 |
| F_X_TER (terrace) | 7 |

- **Insight:** with shortest-route choice **no-one uses the main stair**, because the first floor has its own grade-level exits at the rear. The rear doors are therefore critical. That is exactly what should be checked on site (assumption 6).
- **Highest density:** the zone-12 corridor towards its north exit, about 3 persons/m², which is crowded and slow. SM3, SM4 and R12c all empty into this one 1.6 m corridor.

### c4. Sensitivity analysis (`figures/q6c_sensitivity.png`, `data/sensitivity_summary.csv`)

| Scenario | People | RSET median (s) | RSET 95th pct (s) | What it shows |
|---|---|---|---|---|
| Base | 556 | 160 | 198 | |
| Upper occupancy (ADB factors) | 929 | 296 | 332 | queues dominate: R12c's door (115 people) and the zone-12 corridor |
| 50% head for the main entrance | 556 | 245 | 268 | the main stair (1.21 p/s) and main door overload: about 180 people on the stair, queue of 70+ at the stair head |
| Queue-aware route choice | 556 | 157 | 203 | almost no gain: the base routes are already well balanced |
| Pre-movement fast (30–90 s) | 556 | 153 | 180 | |
| Pre-movement slow (60–300 s) | 556 | 373 | 508 | **the single biggest effect**: RSET tracks pre-movement |
| No room correlation of pre-movement | 556 | 162 | 197 | small effect on the total, but queues are shorter |
| Door flow ×0.75 (1.0 p/m/s) | 556 | 175 | 204 | |
| Door flow ×1.4 (1.85 p/m/s, Seyfried lab data) | 556 | 157 | 203 | above the base, door flow stops being limiting |
| Zone-16 north exit blocked | 556 | 188 | 204 | SM1/SM2 move to the lobby / main stair |
| Zone-12 north exit blocked | 556 | 226 | 250 | the east wing has only the single 0.9 p/s door to the lobby |
| Main entrance blocked | 556 | 227 | 236 | the UG east side has to go through the foyer's 1.2 m door |
| +90 people from floors 2–4 via stair well 14 | 646 | 210 | 245 | the stair-well exit is shared by upper floors |
| Worst credible: upper occupancy + zone-16 exit blocked | 929 | 296 | 332 | the same as upper occupancy, because the east wing controls |

- Reading the table:
  - **pre-movement** controls RSET at normal occupancy;
  - **door and corridor capacity in the east wing** controls RSET at high occupancy;
  - **route choice** (people heading for the familiar main entrance) can add as much as a blocked exit.

### c5. Hand calculation (sanity check; `data/hand_calculation.csv`)

- PD 7974-6 offers two simple hand methods. Use whichever is larger:
  - **(a) low density (no queues):** RSET = Δt_pre(99th) + longest walk/v = 120 + 32/1.34 = **144 s**;
  - **(b–d) flow-controlled ("hydraulic"):** RSET = Δt_pre(1st) + walk + N/c through the controlling opening:

| Hand calculation | RSET (s) |
|---|---|
| (a) low density: 120 s + 32 m / 1.34 m/s | 144 |
| (b) worst room door: SM3, 41 people / 0.92 p/s + 30 s + 7 s | 82 |
| (c) whole building: 556 people / 11.0 p/s (all exits) + walk + 30 s | 105 |
| (d) busiest exit (zone-12 north): 139 / 1.72 p/s + walk + 30 s | 135 |

- **The simulation's median of 160 s is above every hand estimate.** That is expected, because the hand methods treat waiting for late starters and queuing as separate cases. The simulation has both at once: late starters reach a door that is still clearing a queue.
- So the hand methods are a sensible **lower bound**. The simulation adds about 15–25 s on top of the largest one.
- **Historic check:** ADB exit widths were designed so a floor clears its exits in **2.5 minutes** (150 s) of flow. Here the pure flow time is about 30–80 s, so the exits look generous for central occupancy. The delay comes from reaction time, not from exit width.

### c6. RSET estimate and safety margin

- **RSET (from the alarm), central maximal occupancy: about 160 s (median); use 200 s (95th percentile) for design.**
- **RSET at the regulatory upper occupancy: about 300–330 s.**
- **From fire start** (adding about 60 s for detection and alarm, guess): about **260 s** for central occupancy and about **390 s** for upper occupancy.
- **Safety margin (ASET vs RSET), qualitative only:**
  - ASET was not computed. For a lecture theatre or open-plan lab fire, it would need a smoke-filling or zone model (e.g. CFAST, B-RISK) for the time until the smoke layer drops below about 2 m in the escape routes. Typical values for medium t² fires in rooms of this size are of the order of 3–10 minutes;
  - the margin is therefore likely positive for central occupancy. It is **not demonstrated** for the upper occupancy or for slow pre-movement (about 8.5 min);
  - BS 7974 practice is to add a safety factor, or to show that ASET exceeds RSET in the worst credible scenario. The table above provides those worst cases.
- **Main uncertainties, in order:**
  1. pre-movement time (factor of about 3 between the fast and slow assumptions);
  2. whether the rear first-floor doors are true final exits, and the widths of the bottleneck doors;
  3. occupancy (central vs upper changes RSET by about 1.8 times);
  4. route choice.
- **To reduce them:** time a real fire drill (pre-movement and door counts), measure the doors, check the fire strategy drawings, and calibrate the model against the drill. That is the practitioner loop from the lecture slides.

---

## Files and how to run

| Script | What it does | Makes |
|---|---|---|
| `q6a_network.py` | rotates and crops the plan, sets the scale, defines nodes and edges, estimates occupancy, checks travel distances, draws the network | `data/nodes*.csv`, `edges.csv`, `exits.csv`, `travel_distances.csv`; `figures/q6a_network_*.png`; `floor_plan_rotated.png`, `plan_*_floor.png` |
| `q6b_evacuation_abm.py` | the event-driven agent-based model, validation tests V1/V2, one example run | `figures/q6b_validation.png`, `q6b_example_run.png` |
| `q6c_rset.py` | about 1,600 Monte Carlo runs, 14 scenarios, figures, hand calculation, RSET table (about 3 min) | `figures/q6c_*.png`; `data/mc_runs.csv`, `sensitivity_summary.csv`, `exit_usage.csv`, `hand_calculation.csv`, `rset_summary.csv` |

Run them in order: `python q6a_network.py`, then `python q6b_evacuation_abm.py`, then `python q6c_rset.py`.

---

## References

- Klamroth K., Lang B., Seyfried A., Stiglmayr M. (2020). Network simulation for pedestrian flows with HyDEFS. *Collective Dynamics* 5, A24. doi:10.17815/CD.2020.24.
- HM Government (2019, amended 2022). *Approved Document B: Fire safety, Vol. 2*. Table D1 (floor-space factors), Table 2.1 (travel distances).
- BSI (2019). *PD 7974-6: Human factors: life safety strategies, occupant evacuation, behaviour and condition*; BS 7974 (fire safety engineering framework); BS 9999 (2017).
- Gwynne S.M.V., Rosenbaum E.R. (2016). Employing the hydraulic model in assessing emergency movement. *SFPE Handbook of Fire Protection Engineering*, 5th ed., ch. 59 (specific flows, boundary layers, stair speeds).
- Weidmann U. (1993). *Transporttechnik der Fussgänger*. ETH Zürich, Schriftenreihe 90 (fundamental diagram, free speed 1.34 ± 0.26 m/s).
- Seyfried A. et al. (2005). The fundamental diagram of pedestrian movement revisited. *J. Stat. Mech.* P10002 (course reading); Seyfried et al. (2009) bottleneck flows.
- Sime J.D. (1985). Movement toward the familiar: person and place affiliation in a fire entrapment setting. *Environment and Behavior* 17(6).
- Purser D.A., Bensilum M. (2001). Quantification of behaviour for engineering design standards and escape time calculations. *Safety Science* 38.
- University of Bristol, central teaching spaces: Ada Lovelace Building SM1–SM4 pages (seat counts, floor, directions), bristol.ac.uk/directory/learning-facilities/central-teaching-spaces/ada-lovelace-building/.
- University of Bristol Science & Engineering blog (8 Oct 2020). The Ada Lovelace Building: a new home for Engineering Mathematics.
- University of Bristol Estates Office (2016). *Maths Building Precinct: Fire Zones Master*, drawing PMATHS_ALL FLOORS_FZ_E01, 1:500 @ A3 (provided scan).
- Course: TMM microsimulation slides parts 1–5 and Lab 4 notes (Weidmann FD, door flows 1.3–1.9 p/(m·s)); practitioner-studies slides (DIN 18009-2, consultancy process).
