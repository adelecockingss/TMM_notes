# Q6 Practitioner studies: how to answer it (guide)

Sources:
- the brief, page 8 of `TMM202627CourseworkAssignment.pdf`;
- the HyDEFS paper (Klamroth et al. 2020, doi:10.17815/CD.2020.24), read in full;
- the Lab 4 notes (Weidmann FD, door flows);
- the practitioner-studies slides.

The draft answer is `Q6_ANSWER.md`.

## 0. Files and run order

`python q6a_network.py`, then `python q6b_evacuation_abm.py`, then `python q6c_rset.py` (about 3 min). They are explained at the end of `Q6_ANSWER.md`.

## 1. What each part is really asking for

| Part | Marks | What they want to see | Where marks are likely |
|---|---|---|---|
| (a) network | 10 | a drawn network: nodes = start rooms / merges / doors, edges = corridor segments; occupancy for start nodes; length, width and capacity for edges; **assumptions + data sources justified** | a clear figure over the plan; a sensible occupancy method **with a cited source** (ADB Table D1, seat counts); honest, justified simplifications; consistent units |
| (b) simulation | 6 | *your adaptation* of HyDEFS: show that you understood the paper (event queue, load, density-dependent speed on entry) and what you changed; annotated main loop; critical discussion | the kept/changed/added table; **validation against the paper's own test case**; critique of "speed frozen on entry", no smoke, route choice |
| (c) RSET | 4 | a number with uncertainty, built from (a)+(b), "from the moment the alarm sounds" | RSET = Δt_det + Δt_a + Δt_pre + Δt_trav; a distribution, not one number; sensitivity; a hand-calculation check; ASET/safety-margin discussion |

- "Excellent answers go beyond the course". Easy wins here:
  - PD 7974-6 pre-movement;
  - the ADB travel-distance check;
  - reproducing the paper's Fig. 4;
  - the blocked-exit scenarios;
  - the ADB "2.5-minute" exit-width logic.

## 2. Judgement calls you should make yourself (do not just copy mine)

1. **Which floor is "ground (reception level)".** I took the drawing's UPPER GROUND (main doors and reception). Decide whether you agree after visiting.
2. **Central vs upper occupancy as "maximal".** I report both. Pick one as your headline and defend it. Seat counts are "realistic maximum"; ADB factors are the "regulatory maximum".
3. **Pre-movement distribution.** Mine is 1st/99th percentiles of 30/120 s, between the PD 7974-6 "managed, awake and familiar" categories. **Look up the actual PD 7974-6 table** in the library (BSOL) and pick the category yourself (lecture theatre = awake, mostly familiar; level of management; alarm type).
4. **Detection + alarm time.** The brief says "from the moment the fire alarm sounds", so I set it to 0. Say clearly that you have done this.
5. **Route choice for the base case.** Shortest route is conventional. Familiar-route behaviour (Sime 1985) is well documented and made RSET 50% longer here. Decide which is your base and which is the sensitivity.
6. **How much to simplify.** I merged neighbouring small offices into single start nodes. You could merge more (fewer nodes, a clearer figure) to fit the 5 pages.

## 3. What to check by visiting the building (most valuable first)

- [ ] **Are the first-floor rear doors final exits to open air?** Check the zone-12 north double door, the zone-16 north doors, the stair-well-14 outer door and the west terrace steps. My answer depends heavily on this (assumption 6).
- [ ] **Does SM1 have a second exit to an external stair on its south side?** (assumption 7)
- [ ] **Measure door clear widths** (leaf open at 90°, between the stop and the leaf), especially:
  - SM1's doors, SM3, SM4, R12c;
  - the "single door" from the first-floor seating area to the SM3/SM4 corridor;
  - the main entrance, the main stair (between handrails) and the UG south door.
- [ ] **Count seats** in SM1–SM4 and in the unlabelled rooms (UG zone-4 rooms E1/E2, zone-5 rooms R1/R2, the first-floor open area R12c). What are they used for?
- [ ] **Look for fire-exit signs (green running man)** to confirm which doors are escape routes and their direction of travel.
- [ ] **Does the light-blue stair beside the lift on the upper ground reach the first floor?** If yes, add it as a second stair.
- [ ] **Storey height**: count the stair risers and measure one.
- [ ] **Is the glass tower stair reachable from the first floor?**
- [ ] Ask the building manager about the fire strategy: alarm type (one-stage or two-stage), fire wardens, and the last drill time. That gives a real Δt_pre and a real evacuation time to compare against.

## 4. Ideas for going further (beyond the course)

- **Calibrate against a drill:** compare the simulated evacuation curve with drill timings (video door counts).
- **ASET:** a simple smoke-filling calculation for one lecture theatre (t² fire, Zukoski plume) to get a rough ASET. Then state the margin.
- **Optimise like the paper does:** HyDEFS's point is the best split between doors. Sweep the share of SM1/SM2 people sent to the north exit vs the external stair and show the best split (like the paper's Fig. 4/5).
- **Split long edges** into sub-edges (paper Sec. 4, e7A–E) so that "speed frozen on entry" matters less.
- **Mobility-impaired occupants and refuges:** add slow agents (0.5 m/s) and a wait at the refuge.
- **Compare with Lab 4's social-force model** for one bottleneck (the SM1 rear door) and check that the door flow agrees.
- **DIN 18009-2 / RiMEA tests** (mentioned in the lecture slides): run the standard verification tests on the code.

## 5. Things to watch when cutting to 5 pages

- Keep:
  - the network figures (one per floor plus the combined one);
  - the occupancy table;
  - the condensed exits/edges table;
  - the kept/changed/added table;
  - the main loop code;
  - the validation figure;
  - the evacuation curve;
  - the sensitivity box plot;
  - the RSET summary.
- Move to "available on request / repository": the full node and edge CSVs, the long explanations.
- Use bullet points throughout (the brief requires it).
- Flag guesses explicitly: markers reward honesty about data quality.
