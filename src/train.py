import random
import argparse
from pathlib import Path
from collections import deque
from openpyxl import Workbook
import matplotlib.pyplot as plt
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from openpyxl import load_workbook
from torch import initial_seed

# =========================
# Hyperparameters
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NUM_AGENTS = 100          # number of trucks
NODE_FEAT_DIM = 9              # per-truck features
EDGE_FEAT_DIM = 9              # typed stage, compatibility, route, duration, and saving knowledge
GNN_HIDDEN_DIM = 64
Q_HIDDEN_DIM = 64
NUM_ACTIONS = 4 # e.g. [0, 1, 2, 3]
RANDOM_WARMUP_STEPS = 1000
TRAIN_STEP=30000

GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 32
BUFFER_SIZE = 10000
TARGET_UPDATE_FREQ = 200
EPS_START = 1.0
EPS_END = 0.05
EPS_DECAY = RANDOM_WARMUP_STEPS+1000

Schedule=9*60 #minute
TIME_INTERVAL = 10 #minute
#SPEED=[0,60,65,70,75,80,85,90,95,100]
SPEED=[0,60,80,100]
TERMINAL_DISTANCE=200
REWARD_1=200# weight for reward 1
COST_1=100 # weight for reward 1
REWARD_2=1 # weight for reward 2
REWARD_3=0.5# weight for reward 3
COST_3=0.5
# Coefficient for potential-based shaping; it does not duplicate fuel saving.
REWARD_4=0.2
WAIT_COST=0.0
ETA_1=0.1
ETA_2=0.5
ETA_3=0.3
ASSIGNMENT_POLICY = "first_idle"  # first_idle | earliest_available | slack_compatible | platoon_aware
MAX_PLATOON_SIZE = 5
# =========================
# Replay Buffer
# =========================
@dataclass
class Transition:
    obs: torch.Tensor          # [N, F]
    adj: torch.Tensor          # [N, N]
    edge_attr: torch.Tensor    # [N, N, E]
    actions: torch.Tensor      # [N]
    reward: float              # team reward
    next_obs: torch.Tensor     # [N, F]
    next_adj: torch.Tensor     # [N, N]
    next_edge_attr: torch.Tensor # [N, N, E]
    done: float                # 0.0 or 1.0


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, *args):
        self.buffer.append(Transition(*args))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        obs = torch.stack([t.obs for t in batch], dim=0)              # [B, N, F]
        adj = torch.stack([t.adj for t in batch], dim=0)              # [B, N, N]
        edge_attr = torch.stack([t.edge_attr for t in batch], dim=0)  # [B, N, N, E]
        actions = torch.stack([t.actions for t in batch], dim=0)      # [B, N]
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32)
        next_obs = torch.stack([t.next_obs for t in batch], dim=0)    # [B, N, F]
        next_adj = torch.stack([t.next_adj for t in batch], dim=0)    # [B, N, N]
        next_edge_attr = torch.stack([t.next_edge_attr for t in batch], dim=0)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32)
        return (
            obs.to(DEVICE),
            adj.to(DEVICE),
            edge_attr.to(DEVICE),
            actions.to(DEVICE),
            rewards.to(DEVICE),
            next_obs.to(DEVICE),
            next_adj.to(DEVICE),
            next_edge_attr.to(DEVICE),
            dones.to(DEVICE),
        )

    def __len__(self):
        return len(self.buffer)


# =========================
# Simple Graph Encoder
# =========================
class RelationAwareGraphEncoder(nn.Module):
    """
    Edge-conditioned, relation-aware message passing with a feasibility mask.
    Input:
        x   : [B, N, F]
        adj : [B, N, N]
    Output:
        z   : [B, N, H]
    """
    def __init__(self, in_dim, edge_dim, hidden_dim):
        super().__init__()
        self.self_fc = nn.Linear(in_dim, hidden_dim)
        self.neigh_fc = nn.Linear(in_dim, hidden_dim)
        self.edge_fc = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim))
        self.attn_fc = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
        self.out_fc = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, x, adj, edge_attr=None):
        # self feature
        self_part = self.self_fc(x)  # [B, N, H]

        if edge_attr is None:
            edge_attr = x.new_zeros(*adj.shape, EDGE_FEAT_DIM)
        neighbor_state = self.neigh_fc(x).unsqueeze(1).expand(-1, x.size(1), -1, -1)
        message = neighbor_state + self.edge_fc(edge_attr)
        logits = self.attn_fc(edge_attr).squeeze(-1).masked_fill(adj <= 0, -1e9)
        no_neighbor = adj.sum(dim=-1, keepdim=True) == 0
        logits = torch.where(no_neighbor, torch.zeros_like(logits), logits)
        alpha = torch.softmax(logits, dim=-1) * adj
        neigh_part = (alpha.unsqueeze(-1) * message).sum(dim=2)
        h = torch.cat([self_part, neigh_part], dim=-1)
        z = F.relu(self.out_fc(h))                          # [B, N, H]
        return z


# =========================
# Shared Per-Agent Q Network
# =========================
class AgentQNet(nn.Module):
    """
    Shared across all agents.
    Input:
        z : [B, N, H]
    Output:
        q : [B, N, A]
    """
    def __init__(self, in_dim, hidden_dim, num_actions):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, num_actions)

    def forward(self, z):
        h = F.relu(self.fc1(z))
        h = F.relu(self.fc2(h))
        q = self.out(h)
        return q


# =========================
# VDN Mixer
# =========================
class VDNMixer(nn.Module):
    """
    Q_tot = sum_i Q_i
    """
    def forward(self, agent_q_taken):
        # agent_q_taken: [B, N]
        return agent_q_taken.sum(dim=1)  # [B]


# =========================
# CTDE + GNN + VDN Network
# =========================
class CTDE_GNN_VDN(nn.Module):
    def __init__(self, node_feat_dim, gnn_hidden_dim, q_hidden_dim, num_actions):
        super().__init__()
        self.gnn = RelationAwareGraphEncoder(node_feat_dim, EDGE_FEAT_DIM, gnn_hidden_dim)
        self.agent_q = AgentQNet(gnn_hidden_dim, q_hidden_dim, num_actions)
        self.mixer = VDNMixer()

    def forward(self, obs, adj, edge_attr=None):
        # obs: [B, N, F], adj: [B, N, N]
        z = self.gnn(obs, adj, edge_attr)  # [B, N, H]
        q_all = self.agent_q(z)            # [B, N, A]
        return q_all

    def q_tot_from_actions(self, obs, adj, actions, edge_attr=None):
        # actions: [B, N]
        q_all = self.forward(obs, adj, edge_attr)                        # [B, N, A]
        q_taken = q_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)    # [B, N]
        q_tot = self.mixer(q_taken)                                      # [B]
        return q_tot, q_all


# =========================
# Epsilon-greedy action selection
# =========================
def get_epsilon(step):
    return EPS_END + (EPS_START - EPS_END) * max(0.0, (EPS_DECAY - step) / EPS_DECAY)


@torch.no_grad()
def select_actions(model, obs, adj, step, training=True, edge_attr=None):
    """
    obs: [N, F]
    adj: [N, N]
    return: [N]
    """
    model.eval()
    obs_b = obs.unsqueeze(0).to(DEVICE)   # [1, N, F]
    adj_b = adj.unsqueeze(0).to(DEVICE)   # [1, N, N]
    edge_b = edge_attr.unsqueeze(0).to(DEVICE) if edge_attr is not None else None
    q_all = model(obs_b, adj_b, edge_b).squeeze(0)   # [N, A]

    actions = []
    eps = get_epsilon(step) if training else 0.0

    for i in range(q_all.size(0)):
        if obs[i,7].item() == 0:
            a = 0
        else:
            if obs[i, 8].item() == 1:
                # transport中，不能选0
                if training and step < RANDOM_WARMUP_STEPS:
                    a = random.choice(list(range(NUM_ACTIONS))[1:])
                else:
                    if random.random() < eps:
                        a = random.choice(list(range(NUM_ACTIONS))[1:])
                    else:
                        a = torch.argmax(q_all[i, 1:]).item() + 1
            else:
                if training and step < RANDOM_WARMUP_STEPS:
                    if random.random() < 0.05:
                        a = random.randrange(NUM_ACTIONS)
                    else:
                        a = 0
                else:
                    if random.random() < eps:
                        a = random.randrange(NUM_ACTIONS)
                    else:
                        a = torch.argmax(q_all[i]).item()
        actions.append(a)

    return torch.tensor(actions, dtype=torch.long)


# =========================
# Training step
# =========================
def train_step(model, target_model, optimizer, buffer):
    if len(buffer) < BATCH_SIZE:
        return None

    obs, adj, edge_attr, actions, rewards, next_obs, next_adj, next_edge_attr, dones = buffer.sample(BATCH_SIZE)

    # current Q_tot
    q_tot, _ = model.q_tot_from_actions(obs, adj, actions, edge_attr)   # [B]

    # target Q_tot
    with torch.no_grad():
        next_q_all = target_model(next_obs, next_adj, next_edge_attr)  # [B, N, A]
        next_actions = next_q_all.argmax(dim=-1)             # [B, N]
        # 没request -> 只能0
        next_actions[next_obs[:, :, 7] == 0] = 0

        # transport中,非0动作里Q最大的
        transport_mask = (next_obs[:, :, 8] == 1) & (next_obs[:, :, 7] == 1) & (next_actions == 0)

        if transport_mask.any():
            best_nonzero = next_q_all[:, :, 1:].argmax(dim=-1) + 1
            next_actions[transport_mask] = best_nonzero[transport_mask]

        next_q_taken = next_q_all.gather(-1, next_actions.unsqueeze(-1)).squeeze(-1)  # [B, N]
        next_q_tot = target_model.mixer(next_q_taken)        # [B]

        target = rewards + GAMMA * (1.0 - dones) * next_q_tot

    loss = F.mse_loss(q_tot, target)

    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 10.0)
    optimizer.step()

    return loss.item()

@dataclass
class Request:
    request_id: int
    a: float   # departure time window lower bound
    b: float   # arrival time window upper bound
    load: float
# =========================
# Example Environment Stub
# Replace with your truck platooning simulator
# =========================
class DummyTruckEnv:
    """
    Replace this with your actual simulator.

    State per truck example features:
    [position, speed, load, time_slack, dist_to_terminal, in_platoon, request_ready, idle_flag]
    """
    def __init__(self, num_agents):
        self.num_agents = num_agents
        self.max_steps = int(Schedule/TIME_INTERVAL) #30000
        self.step_count = 0
        self.obs = torch.zeros(self.num_agents, NODE_FEAT_DIM)
        self.current_loaded_requests = [-1] * self.num_agents
        self.current_requests=[]
        self.next_request_id = 0
        self.current_time=0
        self.reset()

    def reset(self):
        self.step_count = 0
        self.current_loaded_requests = [-1] * self.num_agents
        self.current_requests = []
        self.next_request_id = 0
        self.current_time = 0
        self.obs = torch.zeros(self.num_agents, NODE_FEAT_DIM)
        #self.obs = torch.rand(self.num_agents, NODE_FEAT_DIM) # change

        self.obs[:, 0] = 0 # position
        self.obs[:, 1] = 0  # speed
        self.obs[:, 2] = 0 # load
        self.obs[:, 3] = 0  # departure_slack
        self.obs[:, 4] = 0  # arrival_slack
        self.obs[:, 5] = TERMINAL_DISTANCE  # dist_to_terminal
        self.obs[:, 6] = 1  #in_platoon_of_No.
        self.obs[:, 7] = 0  # request_ready
        self.obs[:, 8] = 0  # currently transporting


        self.adj, self.edge_attr = self.build_interaction_graph(self.obs)
        return self.obs.clone(), self.adj.clone()

    def load_initial_requests(self, request_list):
        """
        在episode开始前，把main里的request_list全部加入current_requests，
        并且每加入一个就分配给一个agent
        假设每行格式为 [ a, b,load]
        """
        for row in request_list:
            req = Request(
                request_id=self.next_request_id,

                a=float(row[1]),
                b=float(row[2]),
                load=float(row[3])
            )
            self.next_request_id += 1
            self.obs=self.add_request(req)
        self.adj, self.edge_attr = self.build_interaction_graph(self.obs)

    def generate_random_request(self):
        load = random.randint(10*1000, 30*1000)
        a = self.current_time
        shortest_time = int(TERMINAL_DISTANCE / 100 * 60)
        b = random.randint(a+shortest_time,Schedule)
        req = Request(
            request_id=self.next_request_id,
            load=float(load),
            a=float(a),
            b=float(b),
        )
        self.next_request_id += 1
        return req

    def add_request(self, req):
        """
        每次添加一个request到current_requests，都立刻分配给一个agent
        """
        self.current_requests.append(req)
        self.assign_request_to_agent(req)
        return self.obs.clone()

    def assign_request_to_agent(self, req):
        """
        简单策略：分给第一个空闲agent
        空闲定义：当前没有装载request
        """
        candidates = [i for i in range(self.num_agents)
                      if self.current_loaded_requests[i] == -1 and self.obs[i, 0].item() == 0]
        if not candidates:
            return False
        if ASSIGNMENT_POLICY == "slack_compatible":
            i = max(candidates, key=lambda k: float(self.obs[k, 4]))
        elif ASSIGNMENT_POLICY == "platoon_aware":
            # Prefer an idle truck whose assigned-request time window is closest
            # to the new request; fixed-corridor routes have full overlap.
            i = min(candidates, key=lambda k: abs(float(self.obs[k, 4]) - (req.b - self.current_time)))
        else:  # first_idle and earliest_available coincide for currently idle trucks
            i = candidates[0]
        self.current_loaded_requests[i] = req.request_id
        self.obs[i, 2] = req.load
        self.obs[i, 3] = self.current_time-req.a
        self.obs[i, 4] = req.b-self.current_time
        self.obs[i, 5] = TERMINAL_DISTANCE
        self.obs[i, 7] = 1
        self.obs[i, 8] = 0
        return True

    def assign_request_to_agent_on_next_obs(self, req, next_obs):
        for i in range(self.num_agents):
            if self.current_loaded_requests[i] == -1 and next_obs[i, 0].item()==0:
                self.current_loaded_requests[i] = req.request_id

                next_obs[i, 2] = req.load
                next_obs[i, 3] = self.current_time - req.a
                next_obs[i, 4] = req.b - self.current_time
                next_obs[i, 5] = TERMINAL_DISTANCE
                next_obs[i, 7] = 1
                next_obs[i, 8] = 0
                return True
        return False

    def build_interaction_graph(self, obs):
        """Construct a stage-aware, platooning-aware graph.

        Terminal edges connect waiting trucks with compatible departure and
        arrival slack.  En-route edges connect trucks only when their current
        distance, speed difference, and catch-up time make synchronization
        feasible in the next decision interval.  The nine edge features are
        [terminal_stage, enroute_stage, relative_distance, relative_speed,
        catchup_feasibility, slack_compatibility, route_overlap,
        platooning_duration, fuel_saving_potential].  Route overlap is
        explicit even on a corridor, allowing the same encoding to be used by
        a fixed-route multi-OD extension.
        """
        adj = torch.zeros(self.num_agents, self.num_agents)
        edge_attr = torch.zeros(self.num_agents, self.num_agents, EDGE_FEAT_DIM)
        max_speed = float(max(SPEED))
        min_speed = float(min(s for s in SPEED if s > 0))
        reach = max_speed * TIME_INTERVAL / 60.0
        for i in range(self.num_agents):
            for j in range(self.num_agents):
                if i == j or obs[i, 7].item() == 0 or obs[j, 7].item() == 0:
                    continue
                pi, pj = float(obs[i, 0]), float(obs[j, 0])
                si, sj = float(obs[i, 1]), float(obs[j, 1])
                moving_i, moving_j = bool(obs[i, 8].item()), bool(obs[j, 8].item())
                distance = abs(pi - pj)
                slack_gap = abs(float(obs[i, 4]) - float(obs[j, 4]))
                terminal_pair = not moving_i and not moving_j and pi == 0 and pj == 0
                enroute_pair = moving_i and moving_j and distance <= reach
                if terminal_pair:
                    # Both time windows must leave enough room for a common departure.
                    compatible = slack_gap <= TIME_INTERVAL or min(float(obs[i, 4]), float(obs[j, 4])) >= TIME_INTERVAL
                    if not compatible:
                        continue
                    duration = min(float(obs[i, 5]), float(obs[j, 5])) / max_speed
                    potential = min(1.0, duration / (TERMINAL_DISTANCE / max_speed))
                    feat = [1.0, 0.0, 0.0, 0.0, 1.0,
                            1.0 / (1.0 + slack_gap), 1.0, potential, potential]
                elif enroute_pair:
                    follower_speed = max(si, sj)
                    leader_speed = min(si, sj)
                    closing_speed = max(0.0, follower_speed - leader_speed)
                    catchup_time = distance / closing_speed * 60.0 if closing_speed > 0 else float("inf")
                    feasible = catchup_time <= TIME_INTERVAL or distance == 0.0
                    if not feasible:
                        continue
                    potential = max(0.0, 1.0 - distance / max(reach, 1e-6))
                    duration = min(float(obs[i, 5]), float(obs[j, 5])) / max_speed
                    feat = [0.0, 1.0, distance / max(reach, 1e-6), abs(si-sj) / max_speed,
                            1.0, 1.0 / (1.0 + slack_gap), 1.0,
                            min(1.0, duration / (TERMINAL_DISTANCE / max_speed)), potential]
                else:
                    continue
                adj[i, j] = 1.0
                edge_attr[i, j] = torch.tensor(feat)
        return adj, edge_attr

    def build_adj(self, obs):
        """Backward-compatible adjacency-only view for legacy evaluators."""
        return self.build_interaction_graph(obs)[0]

    def find_platoons(self,next_obs):
        next_obs[:, 6] = 1
        trucks = [(i, float(next_obs[i,0]),float(next_obs[i,1])) for i in range(self.num_agents)]
        trucks.sort(key=lambda x: x[1])  # 按位置排序

        platoons = []
        current = [trucks[0][0]]

        for i in range(1, self.num_agents):
            prev_id, prev_pos, prev_speed = trucks[i - 1]
            curr_id, curr_pos, curr_speed = trucks[i]

            gap = curr_pos - prev_pos
            speed_diff = abs(curr_speed - prev_speed)

            if gap ==0 and speed_diff == 0 and prev_speed != 0 and curr_speed != 0:
                current.append(curr_id)

            else:
                if len(current) >= 2:
                    platoons.append(current)
                current = [curr_id]

        if len(current) >= 2:
            platoons.append(current)

        # Enforce the operational platoon-capacity setting rather than allowing
        # arbitrarily long coincident strings of trucks.
        cap = MAX_PLATOON_SIZE if MAX_PLATOON_SIZE > 0 else self.num_agents
        capped_platoons = [group[start:start + cap]
                           for group in platoons
                           for start in range(0, len(group), cap)]
        for platoon in capped_platoons:
            platoon_size = len(platoon)
            for truck_id in platoon:
               next_obs[truck_id, 6] = platoon_size
        return capped_platoons

    def eta_bar(self,platoon_size):
        if platoon_size == 1:
            return 0
        elif platoon_size == 2:
            return (ETA_1 + ETA_3) / 2
        elif platoon_size >= 3:
            return (ETA_1 + (platoon_size - 2) * ETA_2 + ETA_3) / platoon_size
        else:
            raise ValueError("l_kt 必须 >= 1")

    def graph_potential(self, obs):
        """Knowledge potential Phi(s), used only as gamma Phi(s') - Phi(s)."""
        _, edge_attr = self.build_interaction_graph(obs)
        return float(edge_attr[:, :, 8].sum().item() / 2.0)

    def step(self, actions):
        """
        actions in {0,1,2,3}
        Example mapping:
            0 -> wait
            1 -> slow
            2 -> medium
            3 -> fast
        """
        self.step_count += 1
        early_start_count=0
        late_completed_count = 0
        cost=0
        platoon_number=0
        # fake transition
        next_obs = self.obs.clone()

        # speed feature update (index 1)
        actions = actions.clone()
        actions[self.obs[:, 7] == 0] = 0

        action_to_speed = torch.tensor(SPEED[:NUM_ACTIONS], dtype=torch.float32)
        next_obs[:, 1] = action_to_speed[actions]

        # position feature update (index 0)
        next_obs[:, 0] = torch.clamp(next_obs[:, 0] + next_obs[:, 1]*TIME_INTERVAL/60, 0.0, TERMINAL_DISTANCE) # change
        next_obs[:, 5] = torch.clamp(TERMINAL_DISTANCE - next_obs[:, 0], min=0.0)
        reward = 0.0
        potential_before = self.graph_potential(self.obs)
        saved_cost=0.0
        platoons=self.find_platoons(next_obs)
        for platoon in platoons:
            platoon_number +=len(platoon)
        # reward 1: complete request
        for i in range(self.num_agents):
            if self.obs[i, 1].item() == 0 and actions[i] != 0 and self.obs[i, 8].item() == 0:
                next_obs[i, 8] = 1
            if next_obs[i, 0].item()==TERMINAL_DISTANCE and self.obs[i, 8].item()==1:
                next_obs[i, 7] = 0 # finish request, no request
                next_obs[i, 8] = 0  #unbusy
                self.current_loaded_requests[i]=-1
                reward += REWARD_1

        # reward 2: transport cost
            current_request_id = self.current_loaded_requests[i]
            if current_request_id != -1:
                platoon_size=self.obs[i,6]
                eta=self.eta_bar(platoon_size)
                speed=next_obs[i, 1]
                travel_distance=min(TERMINAL_DISTANCE-self.obs[i,0],TIME_INTERVAL*speed/60)
                if speed.item() !=0:
                    reward2 =REWARD_2*( 0.000030838 * 33 *  60 * 60 * travel_distance / speed + 0.000030838 * 0.0027778 * 1.6485  * travel_distance* 1000 * (speed ** 2) / (3.6 * 3.6) -  0.000030838 * 0.0027778 * 1.6485  * travel_distance * 1000 * (speed **2) / (3.6 * 3.6) * eta +  0.000030838 * 0.0027778 * 0.0981 * (45000 * 1000+ self.current_requests[current_request_id].load)* travel_distance )
                    reward-=reward2
                    cost+=( 0.000030838 * 33 * 60 * 60 * travel_distance / speed + 0.000030838 * 0.0027778 * 1.6485  * travel_distance* 1000 * (speed ** 2) / (3.6 * 3.6) -  0.000030838 * 0.0027778 * 1.6485  * travel_distance * 1000 * (speed **2) / (3.6 * 3.6) * eta +  0.000030838 * 0.0027778 * 0.0981 *  (45000 * 1000+ self.current_requests[current_request_id].load) * travel_distance )
                    if reward2<0:
                        ss=1
            #reward 3: penalty for time window


                if current_request_id!=-1:
                    # remaining_travel_time=0
                    # if speed.item() !=0:
                    #     remaining_travel_time =(TERMINAL_DISTANCE-self.obs[i,0])/speed
                    next_time = self.current_time + TIME_INTERVAL
                    departure_slack=next_time-self.current_requests[current_request_id].a
                    #arrival_slack=self.current_requests[current_request_id].b-self.current_time-remaining_travel_time
                    arrival_slack = self.current_requests[current_request_id].b - next_time
                    next_obs[i, 3]=departure_slack
                    next_obs[i, 4]=arrival_slack
                    reward3=0
                    if self.obs[i, 8].item()==1 and next_obs[i, 8].item()==0:
                        if arrival_slack < 0:
                            reward3= REWARD_3* arrival_slack
                            reward += reward3
                            cost-=COST_3*arrival_slack
                            late_completed_count += 1
                    if self.obs[i, 8].item()== 0 and next_obs[i, 8].item()== 1:
                        if departure_slack < 0:
                            reward3 = REWARD_3 * departure_slack
                            reward += reward3
                            cost -= COST_3* departure_slack
                            early_start_count+=1
                    if reward3>0:
                        ss=1
            # Report saving as a physical outcome.  It is already reflected in
            # operating cost, so it is not added a second time to the reward.
                platoon_size = self.obs[i, 6]
                eta = self.eta_bar(platoon_size)
                speed = next_obs[i, 1]
                travel_distance = min(TERMINAL_DISTANCE - self.obs[i, 0], TIME_INTERVAL * speed/60)
                if speed.item() != 0 and platoon_size.item() >1:
                    saved_cost+=( 0.000030838 * 0.0027778 * 1.6485 * travel_distance * 1000 * (speed **2) / (3.6 * 3.6) * eta )
            if self.obs[i, 7].item() == 1 and actions[i].item() == 0:
                reward -= WAIT_COST


        while random.random() < 0.8 and len(self.current_requests)< NUM_AGENTS:
            new_req = self.generate_random_request()
            self.current_requests.append(new_req)
            self.assign_request_to_agent_on_next_obs(new_req, next_obs)

        done = (self.step_count >= self.max_steps) or torch.all(next_obs[:,0] >= TERMINAL_DISTANCE).item()
        self.current_time += TIME_INTERVAL
        self.obs = next_obs
        if done==True:
            cost+= sum(COST_1 for x in self.current_loaded_requests if x != -1)
        potential_after = self.graph_potential(next_obs)
        reward += REWARD_4 * (GAMMA * potential_after - potential_before)
        next_adj, self.edge_attr = self.build_interaction_graph(next_obs)
        self.adj = next_adj
        return next_obs.clone(), next_adj.clone(), float(reward), float(done), late_completed_count, early_start_count,cost,platoon_number,saved_cost


# =========================
# Main
# =========================
def main():
    initial_request_link=r"D:\OneDrive\Desktop_v1\Ran Tanghong\DFTS-ATP\GNN_CTDE\numerical\100Truck\intial_requests.xlsx"
    #initial_request_link=r"C:\Users\Ran Tanghong\OneDrive\Desktop_v1\Ran Tanghong\DFTS-ATP\GNN_CTDE\numerical\100Truck\intial_requests_tightWin.xlsx"
    env = DummyTruckEnv(NUM_AGENTS)

    model = CTDE_GNN_VDN(
        node_feat_dim=NODE_FEAT_DIM,
        gnn_hidden_dim=GNN_HIDDEN_DIM,
        q_hidden_dim=Q_HIDDEN_DIM,
        num_actions=NUM_ACTIONS,
    ).to(DEVICE)

    target_model = CTDE_GNN_VDN(
        node_feat_dim=NODE_FEAT_DIM,
        gnn_hidden_dim=GNN_HIDDEN_DIM,
        q_hidden_dim=Q_HIDDEN_DIM,
        num_actions=NUM_ACTIONS,
    ).to(DEVICE)
    target_model.load_state_dict(model.state_dict())

    optimizer = optim.Adam(model.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE)

    global_step = 0
    num_episodes = int(TRAIN_STEP/Schedule*TIME_INTERVAL)+1
    #import initial requests
    request_list = []

    wb = load_workbook(initial_request_link)
    ws = wb.active

    for row in ws.iter_rows(min_row=2, values_only=True):
        if all(v is None for v in row):
            continue
        request_list.append(list(row))
    buffer_early_start_count = 0
    buffer_normal_start_count = 0
    buffer_platoon_count = 0
    buffer_count=0
    episode_rewards = []
    episode_losses_all = []

    for ep in range(num_episodes):
        obs, adj = env.reset()
        env.load_initial_requests(request_list)
        obs, adj, edge_attr = env.obs.clone(), env.adj.clone(), env.edge_attr.clone()
        episode_reward = 0.0
        episode_losses = []
        done = 0.0
        completed_requests = 0
        late_completed_requests = 0
        early_start_requests = 0
        total_cost = 0.0
        total_saved_cost = 0.0
        total_platoon_number=0
        episode_losses = []

        while not done:


            actions = select_actions(model, obs, adj, global_step, training=True, edge_attr=edge_attr)

            next_obs, next_adj, reward, done,late_count,early_count,cost,platoon_number,saved_cost = env.step(actions)
            next_edge_attr = env.edge_attr.clone()
            late_completed_requests += late_count
            early_start_requests += early_count
            total_cost+=cost
            total_saved_cost+=saved_cost
            total_platoon_number+=platoon_number

            # 统计本 step 完成的 request 数量
            for i in range(env.num_agents):
                if obs[i, 8].item() == 1 and next_obs[i, 8].item() == 0:
                    completed_requests += 1

            for i in range(env.num_agents):
                if obs[i, 8].item() == 0 and next_obs[i, 8].item() == 1:
                    if obs[i, 3].item() < 0:
                        buffer_early_start_count += 1
                    else:
                        buffer_normal_start_count += 1

            if platoon_number != 0:
                buffer_platoon_count+=1

            buffer.push(
                obs.cpu(),
                adj.cpu(),
                edge_attr.cpu(),
                actions.cpu(),
                reward,
                next_obs.cpu(),
                next_adj.cpu(),
                next_edge_attr.cpu(),
                done,
            )
            buffer_count+=1
            loss = train_step(model, target_model, optimizer, buffer)
            if loss is not None:
                episode_losses.append(loss)

            obs, adj, edge_attr = next_obs, next_adj, next_edge_attr
            episode_reward += reward
            global_step += 1

            if global_step % TARGET_UPDATE_FREQ == 0:
                target_model.load_state_dict(model.state_dict())

        avg_loss = sum(episode_losses) / len(episode_losses) if episode_losses else 0.0

        episode_rewards.append(episode_reward)
        episode_losses_all.append(avg_loss)
        unfinished_requests = sum(1 for x in env.current_loaded_requests if x != -1)

        if (ep + 1) % 1 == 0:
            print(f"Episode {ep+1:4d} | Reward: {episode_reward:8.3f} | Loss: {avg_loss:.6f} | Completed: {completed_requests:3d}| unfinished: {unfinished_requests:3d} | LateCompleted: {late_completed_requests:3d}| EarlyStart: {early_start_requests:3d}  | Cost: {total_cost:.6f} |Saved Cost: {total_saved_cost:.6f} |Platoon Number: {total_platoon_number:.6f}")

    torch.save(model.state_dict(), "ctde_gnn_vdn_4action.pth")
    print("Training finished.")
    print(f"Buffer Count {buffer_count:4d} |Buffer Early Start {buffer_early_start_count:4d} | Buffer Normal Start : {buffer_normal_start_count:8.3f}| Buffer Platoon : {buffer_platoon_count:8.3f}")

    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(episode_rewards) + 1), episode_rewards)
    plt.xlabel("Episode")
    plt.ylabel("Episode Reward")
    plt.title("Episode Reward")
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(episode_losses_all) + 1), episode_losses_all)
    plt.xlabel("Episode")
    plt.ylabel("Episode Average Loss")
    plt.title("Episode Loss")
    plt.grid(True)
    plt.show()

    wb = Workbook()
    ws = wb.active
    ws.title = "training_log"

    # 表头
    ws.append(["episode", "episode_reward", "episode_avg_loss"])

    # 数据
    for i in range(len(episode_rewards)):
        ws.append([i + 1, episode_rewards[i], episode_losses_all[i]])

    # 保存到桌面
    save_path = r"D:\OneDrive\Desktop\training_log.xlsx"
    wb.save(save_path)

    print(f"Excel saved to: {save_path}")
if __name__ == "__main__":
    main()

