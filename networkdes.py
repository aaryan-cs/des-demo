import simpy
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from pulp import LpProblem, LpMinimize, LpMaximize, LpVariable, lpSum, LpBinary, LpStatus, LpContinuous, value
from collections import defaultdict

## --- Parameters --- ##
RANDOM_SEED = 42
HEADWAY = 1.0  # Min time between trains on the same section
DECISION_BATCH_MAX = 8 # Max trains in one MILP batch
BIG_M = 1e5
SIM_TIME = 250
TOTAL_TRAINS = 30

# --- Network Definition --- ##
def create_rail_network():
    """Creates the railway network topology using networkx."""
    G = nx.DiGraph()
    # A central junction connecting three stations
    G.add_edge('Station_A', 'Junction_1', id='S1', travel_time=5.0)
    G.add_edge('Junction_1', 'Station_A', id='S1_ret', travel_time=5.0)
    
    G.add_edge('Station_B', 'Junction_1', id='S2', travel_time=4.0)
    G.add_edge('Junction_1', 'Station_B', id='S2_ret', travel_time=4.0)

    G.add_edge('Junction_1', 'Station_C', id='S3', travel_time=6.0)
    G.add_edge('Station_C', 'Junction_1', id='S3_ret', travel_time=6.0)

    # Define some possible routes through the network
    routes = {
        'R1': ['S1', 'S3'],         # A -> C
        'R2': ['S2', 'S3'],         # B -> C
        'R3': ['S3_ret', 'S1_ret'], # C -> A
        'R4': ['S2', 'S1_ret']      # B -> A
    }
    return G, routes

## --- Data Structures --- ##
class Train:
    """Represents a train with its route and properties."""
    def __init__(self, env, tid, arrival_time, route_id, route_sections, network_graph, weight=1.0):
        self.env = env
        self.tid = tid
        self.arrival_time = arrival_time
        self.route_id = route_id
        self.route_sections = route_sections # List of section IDs, e.g., ['S1', 'S3']
        self.graph = network_graph
        self.weight = weight
        
        # State tracking
        self.current_section_idx = -1
        self.section_entry_time = {} # a log of when it enters each section
        self.section_exit_time = {}

        # Events for controller communication
        self._proceed_events = {section: env.event() for section in self.route_sections}
        self.action = env.process(self.process())

    def process(self):
        """The train's process: arrive, traverse route, and depart."""
        # Arrive at the network
        yield self.env.timeout(self.arrival_time - self.env.now if self.arrival_time > self.env.now else 0)
        print(f"[{self.env.now:.2f}] Train {self.tid} (w={self.weight}) arrives for route {self.route_id} {self.route_sections}")

        # Request permission for each section in the route sequentially
        for idx, section_id in enumerate(self.route_sections):
            self.current_section_idx = idx
            
            # Register with the controller for the upcoming section
            controller.register_train_for_section(self, section_id)
            
            # Wait for the controller's signal to proceed
            scheduled_start_time = yield self._proceed_events[section_id]
            
            # If scheduled in the future, wait until that time
            if scheduled_start_time > self.env.now:
                yield self.env.timeout(scheduled_start_time - self.env.now)
            
            self.section_entry_time[section_id] = self.env.now
            travel_time = self.graph.edges[self.get_edge_for_section(section_id)]['travel_time']
            
            print(f"[{self.env.now:.2f}] Train {self.tid} ENTERS section {section_id} (travel_time={travel_time:.2f})")
            
            yield self.env.timeout(travel_time)
            
            self.section_exit_time[section_id] = self.env.now
            print(f"[{self.env.now:.2f}] Train {self.tid} EXITS section {section_id}")
            
            # Notify controller that section is now clear
            controller.notify_section_cleared(self, section_id)
            
    def get_edge_for_section(self, section_id):
        """Finds the edge tuple (u, v) corresponding to a section_id."""
        for u, v, data in self.graph.edges(data=True):
            if data['id'] == section_id:
                return (u, v)
        return None

## --- Controllers --- ##
class NetworkController:
    """Base class for controllers."""
    def __init__(self, env, network_graph, headway=HEADWAY):
        self.env = env
        self.graph = network_graph
        self.sections = {data['id']: (u,v) for u,v,data in network_graph.edges(data=True)}
        self.headway = headway
        
        self.log = [] # Log of completed train journeys
        self.waiting_queues = defaultdict(list) # Trains waiting for each section
        self.in_section = defaultdict(lambda: None) # Which train is in each section
    
    def register_train_for_section(self, train, section_id):
        raise NotImplementedError

    def notify_section_cleared(self, train, section_id):
        # Update state
        self.in_section[section_id] = None
        
        # Log if it's the last section of the route
        if train.route_sections.index(section_id) == len(train.route_sections) - 1:
            self.log.append({
                'tid': train.tid,
                'arrival': train.arrival_time,
                'start': train.section_entry_time[train.route_sections[0]],
                'end': train.section_exit_time[section_id],
                'weight': train.weight,
                'route': train.route_id
            })

class MILPController(NetworkController):
    """Schedules trains using a rolling horizon MILP."""
    def __init__(self, env, network_graph, objective='min_weighted_delay', headway=HEADWAY):
        super().__init__(env, network_graph, headway)
        self.objective = objective
        self.is_solving = False # A lock to prevent concurrent solves
        
    def register_train_for_section(self, train, section_id):
        """A train arrives at a section; add to queue and trigger solver if needed."""
        self.waiting_queues[section_id].append(train)
        if not self.is_solving:
            self.env.process(self.solve_and_schedule())

    def notify_section_cleared(self, train, section_id):
        """When a section is cleared, trigger a new decision round."""
        super().notify_section_cleared(train, section_id)
        # Check if there are any waiting trains anywhere that might be able to move
        if any(self.waiting_queues.values()) and not self.is_solving:
            self.env.process(self.solve_and_schedule())
            
    def solve_and_schedule(self):
        """The core MILP solver process."""
        self.is_solving = True
        yield self.env.timeout(0.01) # Small delay to allow state to settle

        env_now = self.env.now

        # Gather a batch of all waiting trains across the network
        all_waiting = []
        for queue in self.waiting_queues.values():
            all_waiting.extend(queue)
        
        # Deduplicate and sort by arrival time to be fair
        batch = sorted(list(set(all_waiting)), key=lambda t: t.arrival_time)[:DECISION_BATCH_MAX]
        
        if not batch:
            self.is_solving = False
            return

        print(f"[{env_now:.2f}] --- MILP Solver triggered for {len(batch)} trains ---")
        
        prob = LpProblem("TrainScheduling", LpMinimize)
        
        # --- Variables ---
        # s[train][section] = start time of a train on a given section
        s = defaultdict(dict)
        for train in batch:
            # Only create variables for the sections this train needs to traverse from its current position
            start_idx = train.current_section_idx + 1
            for sec_id in train.route_sections[start_idx:]:
                s[train.tid][sec_id] = LpVariable(f"s_{train.tid}_{sec_id}", lowBound=env_now, cat=LpContinuous)
        
        # x[t1][t2][sec] = 1 if t1 precedes t2 on section sec
        x = defaultdict(lambda: defaultdict(dict))

        # --- Objective Function ---
        if self.objective == 'min_weighted_delay':
            # Minimize sum of weighted delays at the start of their journey
            objective = lpSum([
                t.weight * (s[t.tid][t.route_sections[0]] - t.arrival_time) 
                for t in batch if t.route_sections[0] in s[t.tid]
            ])
            prob += objective
        elif self.objective == 'min_max_lateness':
            # Minimize the maximum lateness (delay)
            max_lateness = LpVariable("max_lateness", lowBound=0)
            prob += max_lateness
            for t in batch:
                if t.route_sections[0] in s[t.tid]:
                   prob += max_lateness >= (s[t.tid][t.route_sections[0]] - t.arrival_time)

        # --- Constraints ---
        for i, t1 in enumerate(batch):
            # 1. Route Progression: Must finish one section before starting the next
            start_idx = t1.current_section_idx + 1
            for k in range(start_idx, len(t1.route_sections) - 1):
                curr_sec = t1.route_sections[k]
                next_sec = t1.route_sections[k+1]
                travel_time = self.graph.edges[t1.get_edge_for_section(curr_sec)]['travel_time']
                prob += s[t1.tid][next_sec] >= s[t1.tid][curr_sec] + travel_time

            # 2. Conflict Resolution on Shared Sections
            for j, t2 in enumerate(batch):
                if i >= j: continue
                
                # Find common sections they are both waiting for
                t1_future_secs = set(t1.route_sections[t1.current_section_idx+1:])
                t2_future_secs = set(t2.route_sections[t2.current_section_idx+1:])
                common_sections = t1_future_secs.intersection(t2_future_secs)
                
                for sec_id in common_sections:
                    x[t1.tid][t2.tid][sec_id] = LpVariable(f"x_{t1.tid}_{t2.tid}_{sec_id}", cat=LpBinary)
                    t1_travel = self.graph.edges[t1.get_edge_for_section(sec_id)]['travel_time']
                    t2_travel = self.graph.edges[t2.get_edge_for_section(sec_id)]['travel_time']

                    # s_j >= s_i + travel_i + headway - M*(1-x_ij)
                    prob += s[t2.tid][sec_id] >= s[t1.tid][sec_id] + t1_travel + self.headway - BIG_M * (1 - x[t1.tid][t2.tid][sec_id])
                    # s_i >= s_j + travel_j + headway - M*x_ij
                    prob += s[t1.tid][sec_id] >= s[t2.tid][sec_id] + t2_travel + self.headway - BIG_M * x[t1.tid][t2.tid][sec_id]

        # 3. Section Occupation: Must wait for currently running trains
        for sec_id, running_train in self.in_section.items():
            if running_train:
                # Estimate when the running train will finish
                t_travel = self.graph.edges[running_train.get_edge_for_section(sec_id)]['travel_time']
                t_entry = running_train.section_entry_time[sec_id]
                expected_finish = t_entry + t_travel
                
                for t in batch:
                    if sec_id in s[t.tid]:
                        prob += s[t.tid][sec_id] >= expected_finish + self.headway

        # --- Solve ---
        prob.solve()

        # --- Dispatch ---
        # ... inside solve_and_schedule ...
        if LpStatus[prob.status] == "Optimal":
            for train in batch:
                # ... (logic to find next_sec_id and check if a solution exists for it)
                next_section_idx = train.current_section_idx + 1
                if next_section_idx < len(train.route_sections):
                    next_sec_id = train.route_sections[next_section_idx]
                    if next_sec_id in s[train.tid]:
                        start_time = value(s[train.tid][next_sec_id])

                # Check if the train's proceed event has not already been triggered
                        if not train._proceed_events[next_sec_id].triggered:
                            train._proceed_events[next_sec_id].succeed(start_time)
                    
                    # --- THE FIX IS HERE ---
                    # Only remove the train if it is actually in the waiting list.
                    if train in self.waiting_queues[next_sec_id]:
                        self.waiting_queues[next_sec_id].remove(train)
                        self.in_section[next_sec_id] = train
                    else:
                        # This is not an error, just a state update that already occurred.
                        # We can print a warning for debugging if we want.
                        print(f"[{env_now:.2f}] Info: Train {train.tid} was already dispatched from queue {next_sec_id}.")
            
        self.is_solving = False

class FIFOController(NetworkController):
    """Schedules trains on a simple First-In-First-Out basis."""
    def __init__(self, env, network_graph, headway=HEADWAY):
        super().__init__(env, network_graph, headway)
        # In FIFO, each section is a simple SimPy resource
        self.section_resources = {sec_id: simpy.Resource(env, capacity=1) for sec_id in self.sections}
    
    def register_train_for_section(self, train, section_id):
        # In FIFO, the train process itself handles resource requests.
        # This controller only needs to log. We pass it to the train process.
        pass

    def get_resource_for_section(self, section_id):
        return self.section_resources[section_id]
        
    def notify_section_cleared(self, train, section_id):
        super().notify_section_cleared(train, section_id)

# Modify Train process to work with FIFO Controller
def fifo_train_process(train, fifo_controller):
    """A separate train process tailored for the simple FIFO controller."""
    yield train.env.timeout(train.arrival_time - train.env.now if train.arrival_time > train.env.now else 0)
    print(f"[{train.env.now:.2f}] Train {train.tid} (w={train.weight}) arrives for route {train.route_id} {train.route_sections}")

    for idx, section_id in enumerate(train.route_sections):
        resource = fifo_controller.get_resource_for_section(section_id)
        travel_time = train.graph.edges[train.get_edge_for_section(section_id)]['travel_time']
        
        with resource.request() as req:
            yield req # Wait for access to the section
            
            # We got the resource, now proceed
            train.section_entry_time[section_id] = train.env.now
            print(f"[{train.env.now:.2f}] Train {train.tid} ENTERS section {section_id} (travel_time={travel_time:.2f})")
            
            yield train.env.timeout(travel_time)
            
            # Add headway hold
            yield train.env.timeout(fifo_controller.headway)

            train.section_exit_time[section_id] = train.env.now
            print(f"[{train.env.now:.2f}] Train {train.tid} EXITS section {section_id}")
            
            fifo_controller.notify_section_cleared(train, section_id)
            
## --- Simulation Setup & Execution --- ##
def generate_trains(env, num_trains, G, routes, controller):
    """Generates trains with random routes and arrival times."""
    route_ids = list(routes.keys())
    for i in range(num_trains):
        arrival = random.expovariate(1 / 4.0) * i
        route_id = random.choice(route_ids)
        weight = 2.0 if random.random() < 0.25 else 1.0 # 25% are high priority
        
        # For FIFO, we need to create trains with the special FIFO process
        if isinstance(controller, FIFOController):
            train = Train(env, f"T{i+1}", arrival, route_id, routes[route_id], G, weight)
            train.action = env.process(fifo_train_process(train, controller)) # overwrite process
        else: # For MILP, the original Train class process is used
            Train(env, f"T{i+1}", arrival, route_id, routes[route_id], G, weight)

def run_simulation(controller_class, **kwargs):
    """Runs a complete simulation with a given controller and returns the log."""
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    env = simpy.Environment()
    G, routes = create_rail_network()
    
    # This is a global for simplicity, to be accessible by Train instances
    global controller
    controller = controller_class(env, G, **kwargs)
    
    generate_trains(env, TOTAL_TRAINS, G, routes, controller)
    env.run(until=SIM_TIME)
    
    return pd.DataFrame(controller.log)

def analyze_and_plot(df_milp, df_fifo):
    """Calculates KPIs and plots the results."""
    
    # --- KPI Calculation ---
    df_milp['delay'] = df_milp['start'] - df_milp['arrival']
    df_fifo['delay'] = df_fifo['start'] - df_fifo['arrival']
    
    kpis = {
        'MILP': {
            'Avg Delay': df_milp['delay'].mean(),
            '95th Pct Delay': df_milp['delay'].quantile(0.95),
            'Max Delay': df_milp['delay'].max(),
            'Throughput': len(df_milp)
        },
        'FIFO': {
            'Avg Delay': df_fifo['delay'].mean(),
            '95th Pct Delay': df_fifo['delay'].quantile(0.95),
            'Max Delay': df_fifo['delay'].max(),
            'Throughput': len(df_fifo)
        }
    }
    
    print("\n--- KPI Comparison ---")
    kpi_df = pd.DataFrame(kpis)
    print(kpi_df.round(2).to_string())
    
    # --- Gantt Chart Visualization ---
    # We need to reshape the data for a per-section Gantt
    # This is a bit complex, so we will create a simple per-train gantt for now.
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    
    for ax, df, title in zip(axes, [df_milp, df_fifo], ['MILP Controller', 'FIFO Controller']):
        df = df.sort_values('start').reset_index()
        for idx, row in df.iterrows():
            color = 'C1' if row['weight'] > 1.0 else 'C0'
            ax.barh(row['tid'], row['end'] - row['start'], left=row['start'], color=color, alpha=0.8)
            ax.text(row['start'] + 0.1, row['tid'], f"{row['route']}", va='center', ha='left', fontsize=8, color='white')
        ax.set_title(title)
        ax.set_ylabel("Train ID")
        ax.grid(axis='x', linestyle='--', alpha=0.6)
        
    axes[1].set_xlabel("Time")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    
    print("Running simulation with MILP Controller...")
    df_milp_results = run_simulation(MILPController, objective='min_weighted_delay')
    
    print("\nRunning simulation with FIFO Controller...")
    df_fifo_results = run_simulation(FIFOController)
    
    analyze_and_plot(df_milp_results, df_fifo_results)