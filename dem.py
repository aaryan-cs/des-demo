"""
SimPy + MILP example: single section with conflict resolution via MILP.
- Each train has: id, arrival_time, service_time (time to traverse section), priority weight.
- When trains queue (conflict), the controller solves an MILP to decide start times/ordering.
- Objective: minimize sum(weight * delay) where delay = start_time - arrival_time.
- At the end we plot a simple Gantt chart showing each train's start and end on the section.
"""

import simpy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pulp import LpProblem, LpMinimize, LpVariable, lpSum, LpBinary, LpStatus, LpContinuous, value

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# -----------------------
# Parameters (tune these)
# -----------------------
HEADWAY = 1.0          # minimum time between trains on the same section
DECISION_BATCH_MAX = 6 # maximum number of waiting trains to decide at once (keeps MILP small)
BIG_M = 1e5

# -----------------------
# Data structures & logs
# -----------------------
class Train:
    def __init__(self, env, tid, arrival_time, service_time, weight=1.0, direction='A->B'):
        self.env = env
        self.tid = tid
        self.arrival_time = arrival_time
        self.service_time = service_time
        self.weight = weight
        self.direction = direction
        self.start_time = None
        self.end_time = None
        self._proceed_event = env.event()  # event signalled by controller with allowed start time

    def process(self, controller):
        # train arrives, registers with controller and waits until allowed to proceed
        yield self.env.timeout(self.arrival_time - self.env.now) if self.arrival_time > self.env.now else self.env.timeout(0)
        print(f"[{self.env.now:.2f}] Train {self.tid} arrives (service={self.service_time}, w={self.weight})")
        controller.register_train(self)
        # wait until controller signals proceed
        start_allow = yield self._proceed_event
        # start_allow can carry the scheduled start time
        scheduled_start = start_allow if isinstance(start_allow, (int, float)) else self.env.now
        # If the MILP scheduled a start in the future, wait until that time
        if scheduled_start > self.env.now:
            yield self.env.timeout(scheduled_start - self.env.now)
        self.start_time = self.env.now
        print(f"[{self.env.now:.2f}] Train {self.tid} enters section (scheduled {scheduled_start:.2f})")
        yield self.env.timeout(self.service_time)  # occupy section
        self.end_time = self.env.now
        print(f"[{self.env.now:.2f}] Train {self.tid} leaves section (duration={self.service_time})")
        # notify controller that train has cleared
        controller.notify_cleared(self)

# -----------------------
# Controller
# -----------------------
class SectionController:
    def __init__(self, env, headway=HEADWAY):
        self.env = env
        self.headway = headway
        self.waiting = []      # trains waiting for the section (Train objects)
        self.in_section = []   # trains currently occupying (should be max 1 for single-section)
        self.log = []          # capture (train_id, arrival, start, end, weight)
        # a process to periodically check and resolve (optional). We will also trigger on arrival.
        self.action = env.process(self._monitor_loop())

    def register_train(self, train):
        # called by train when arriving
        self.waiting.append(train)
        # After register, trigger immediate decision (could be delayed or batched)
        # We'll interrupt the monitor loop by triggering a wake-up
        # we'll just call solve_and_schedule now to avoid complexity
        # However to avoid flooding MILP calls, we only solve when there is a conflict (len>=2) or controller idle.
        if len(self.waiting) >= 2 or (len(self.waiting) == 1 and not self.in_section):
            # schedule decision right away
            self.env.process(self.solve_and_schedule())

    def notify_cleared(self, train):
        # called by train when finished
        if train in self.in_section:
            self.in_section.remove(train)
        # log
        self.log.append({
            'tid': train.tid,
            'arrival': train.arrival_time,
            'start': train.start_time,
            'end': train.end_time,
            'weight': train.weight,
            'service': train.service_time
        })
        # if trains still waiting, trigger next decision
        if self.waiting:
            self.env.process(self.solve_and_schedule())

    def _monitor_loop(self):
        # fallback monitor: wakes up occasionally to solve if anything outstanding
        while True:
            yield self.env.timeout(5.0)
            if self.waiting:
                self.env.process(self.solve_and_schedule())

    def solve_and_schedule(self):
        yield self.env.timeout(0)
        # If controller is busy (someone in_section), we can still schedule future starts
        # We'll consider up to DECISION_BATCH_MAX earliest-arriving waiting trains
        if not self.waiting:
            return
        # Sort waiting by arrival time
        self.waiting.sort(key=lambda tr: tr.arrival_time)
        batch = self.waiting[:DECISION_BATCH_MAX]
        n = len(batch)
        env_now = self.env.now

        # If only one and section is free, let it go now (or at its arrival)
        if n == 1 and not self.in_section:
            tr = batch[0]
            start = max(tr.arrival_time, env_now)
            # signal the train to proceed at start
            tr._proceed_event.succeed(start)
            # move it from waiting to in_section
            self.waiting.remove(tr)
            self.in_section.append(tr)
            return

        # Build MILP:
        # Variables:
        # s_i >= arrival_i  (start times)
        # x_ij binary = 1 if i precedes j
        # u_i continuous for MTZ (avoid subtours)
        prob = LpProblem("section_sequencing", LpMinimize)

        s = {i: LpVariable(f"s_{i}", lowBound=0, cat=LpContinuous) for i in range(n)}
        x = {}
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                x[(i, j)] = LpVariable(f"x_{i}_{j}", cat=LpBinary)
        # MTZ u variables
        u = {i: LpVariable(f"u_{i}", lowBound=1, upBound=n, cat=LpContinuous) for i in range(n)}

        # Objective: minimize sum(weight * delay) where delay = max(0, s_i - arrival_i)
        # s_i >= arrival_i constraints enforce s_i >= arrival_i; so delay = s_i - arrival_i
        objective = lpSum([batch[i].weight * (s[i] - batch[i].arrival_time) for i in range(n)])
        prob += objective

        # Constraints: start >= arrival
        for i in range(n):
            prob += s[i] >= batch[i].arrival_time

        # For each pair, enforce ordering: either i before j OR j before i
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                # precedence ordering variable meaning i before j => s_j >= s_i + service_i + headway - M*(1 - x_ij)
                prob += s[j] >= s[i] + batch[i].service_time + self.headway - BIG_M * (1 - x[(i, j)])
                prob += x[(i, j)] + x[(j, i)] == 1

        # Avoid cycles using MTZ constraints
        for i in range(1, n):
            prob += u[i] >= 1
            prob += u[i] <= n
        prob += u[0] >= 1
        prob += u[0] <= n
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                prob += u[i] - u[j] + n * x[(i, j)] <= n - 1

        # If section currently occupied, ensure new starts respect current in_section trains:
        # For simplicity, we ensure every s_i >= max(env_now, arrival) and if someone is in_section,
        # we force s_i >= in_section_end + headway or use the pairwise constraints by inserting a dummy "in-section" baseline.
        # We'll ensure s_i >= env_now if section busy, plus headway after last expected end.
        if self.in_section:
            # compute earliest possible start after currently in-section trains
            last_end = max([t.end_time if t.end_time else env_now + t.service_time for t in self.in_section])
            for i in range(n):
                prob += s[i] >= last_end + self.headway

        # Solve
        prob.solve()

        if LpStatus[prob.status] != "Optimal":
            print(f"[{env_now:.2f}] MILP did not find optimal solution, status={LpStatus[prob.status]}. Falling back to FIFO.")
            # fallback: simple FIFO scheduling
            scheduled_time = max(env_now, batch[0].arrival_time)
            for tr in batch:
                tr._proceed_event.succeed(scheduled_time)
                scheduled_time += tr.service_time + self.headway
                if tr in self.waiting:
                    self.waiting.remove(tr)
                    self.in_section.append(tr)
            return

        # Extract start times
        s_vals = {i: value(s[i]) for i in range(n)}
        # For numerical stability, ensure starts >= now
        for i in range(n):
            if s_vals[i] < env_now - 1e-6:
                s_vals[i] = env_now

        # Signal each train with its scheduled start
        # We should remove scheduled trains from waiting list and append to in_section
        # However do so carefully: only remove trains whose scheduled start is not far in the future? We'll remove them to avoid re-decide duplicates.
        for i, tr in enumerate(batch):
            scheduled_start = float(s_vals[i])
            # succeed the train's proceed event with the scheduled start
            if not tr._proceed_event.triggered:
                tr._proceed_event.succeed(scheduled_start)
            if tr in self.waiting:
                self.waiting.remove(tr)
            # Mark as in_section if scheduled to start soon; else it remains logically scheduled and will be in_section when it actually starts.
            # For simplicity, add to in_section immediately to prevent other solves including them.
            self.in_section.append(tr)

        # done

# -----------------------
# Simulation generator
# -----------------------
def generate_trains(env, controller, arrival_pattern='poisson', total_trains=15):
    # Create trains with varied arrival times and priorities
    trains = []
    current = 0.0
    for i in range(total_trains):
        if arrival_pattern == 'poisson':
            # use exponential inter-arrival times
            ia = random.expovariate(1/4.0)  # mean 4 time units
            current += ia
        elif arrival_pattern == 'bunched':
            current += random.uniform(0.0, 1.0) if i % 5 != 0 else random.uniform(0.0, 0.5)
        else:
            current += random.uniform(1.0, 3.0)
        service = random.uniform(1.5, 3.5)  # traversal time
        # assign higher weight to some (simulate express / higher priority)
        weight = 2.0 if random.random() < 0.2 else 1.0
        t = Train(env, tid=f"T{i+1}", arrival_time=current, service_time=service, weight=weight)
        trains.append(t)
        env.process(t.process(controller))
    return trains

# -----------------------
# Run simulation
# -----------------------
def run_sim(seed=RANDOM_SEED, sim_time=200, total_trains=20):
    random.seed(seed)
    np.random.seed(seed)
    env = simpy.Environment()
    controller = SectionController(env)
    trains = generate_trains(env, controller, arrival_pattern='poisson', total_trains=total_trains)
    env.run(until=sim_time)
    # Create DataFrame of logged trains
    df = pd.DataFrame(controller.log)
    df.sort_values('start', inplace=True)
    return df, trains

if __name__ == "__main__":
    df, trains = run_sim(seed=RANDOM_SEED, sim_time=200, total_trains=25)
    print("\nSimulation results (ordered by start):")
    print(df.to_string(index=False))

    # Plot Gantt chart
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(df))
    colors = []
    for i, row in df.iterrows():
        start = row['start']
        end = row['end']
        tid = row['tid']
        color = 'C1' if row['weight'] > 1.0 else 'C0'
        ax.barh(tid, end - start, left=start, height=0.6)
        ax.text(start + 0.01, tid, f"{start:.1f}-{end:.1f}", va='center', fontsize=8)
    ax.set_xlabel("Time")
    ax.set_title("Section Occupancy Gantt Chart (per train)")
    plt.tight_layout()
    plt.show()
    df.to_csv("simulation_results.csv", index=False)