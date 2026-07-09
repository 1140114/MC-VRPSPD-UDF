"""
消融实验 变体3: T-ALNS (Traditional ALNS, w/o DRL)
彻底剥离深度强化学习智能体，退化为传统基于轮盘赌自适应权重的 ALNS
"""
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import random
import time
import copy
import openpyxl
from typing import List, Tuple, Optional, Dict, Union
from dataclasses import dataclass, field


# =====================
# 数据模型与个体定义 (保持不变)
# =====================
@dataclass
class Customer:
    idx: int
    x: float
    y: float
    demand_delivery: np.ndarray
    demand_pickup: np.ndarray
    ltime: float
    rtime: float
    stime: float


@dataclass
class Vehicle:
    idx: int
    v_standard: float
    load_max: float
    fuel_tank: float
    fuelCon_dist: float
    fuelCon_increment: float
    fuelCon_idle: float
    fuelCon_cool: float
    compensation_cool: float


@dataclass
class Good:
    idx: int
    value_good: float
    rate_cargo: float
    rate_extra: float
    weight_wl: float
    factor_time: float
    factor_difficult: float


@dataclass
class ProblemDate:
    depot: Customer
    customers: List[Customer]
    vehicles: List[Vehicle]
    goods: List[Good]
    distance_matrix: np.ndarray
    roadConFac_matrix: np.ndarray
    good_conflict_matrix: np.ndarray
    vehicle_approval_matrix: np.ndarray
    cus_sensitivity_matrix: np.ndarray
    gamma_k: float = 0.0
    Cost_salary: float = 0.0
    Cost_unfair_time: float = 0.0
    Cost_unfair_work: float = 0.0
    Cost_early: float = 0.0
    Cost_late: float = 0.0
    Cost_load: float = 0.0
    Cost_fixed: float = 0.0
    Cost_fuel: float = 0.0


@dataclass
class Route:
    vehicle: Vehicle
    customers: List[Customer]


@dataclass
class Solution:
    routes: List[Route] = field(default_factory=list)
    unassigned: List[Customer] = field(default_factory=list)
    total_cost: float = float('inf')


# =====================
# 数据计算模块 (保持完全不变)
# =====================
def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def build_distance_matrix(depot: Customer, customer: List[Customer]) -> np.ndarray:
    nodes = [depot] + customer
    n = len(nodes)
    dist_matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                dist_matrix[i, j] = 0
            else:
                dist_matrix[i, j] = euclidean_distance((nodes[i].x, nodes[i].y), (nodes[j].x, nodes[j].y))
    return dist_matrix


def calculate_robust_travel_time(route_nodes: List[Customer], vehivle: Vehicle, problem: ProblemDate) -> List[float]:
    n_edges = len(route_nodes) - 1
    t0_list = np.zeros(n_edges)
    lambda_max_list = np.zeros(n_edges)

    for i in range(n_edges):
        u_idx = route_nodes[i].idx
        v_idx = route_nodes[i + 1].idx
        dist = problem.distance_matrix[u_idx, v_idx]
        t0_list[i] = dist / vehivle.v_standard
        lambda_max_list[i] = problem.roadConFac_matrix[u_idx, v_idx]

    lambda_realized = np.zeros(n_edges)
    remaining_budget = problem.gamma_k
    sorted_indices = np.argsort(-t0_list)

    for idx in sorted_indices:
        if remaining_budget <= 0: break
        alloc_lambda = min(lambda_max_list[idx], remaining_budget)
        lambda_realized[idx] = alloc_lambda
        remaining_budget -= alloc_lambda

    actual_travel_times = t0_list * (1 + lambda_realized)
    return actual_travel_times.tolist()


def calculate_time_windows(route_nodes: List[Customer], travel_times: List[float]) -> Tuple[
    List[float], List[float], List[float]]:
    n_nodes = len(route_nodes)
    at = [0.0] * n_nodes
    wt = [0.0] * n_nodes
    lt = [0.0] * n_nodes
    lt[0] = 0.0
    for i in range(1, n_nodes):
        node = route_nodes[i]
        at[i] = lt[i - 1] + travel_times[i - 1]
        wt[i] = max(0.0, node.ltime - at[i])
        lt[i] = at[i] + wt[i] + node.stime
    return at, wt, lt


def get_route_edge_loads(route_nodes: List[Customer], num_goods: int) -> np.ndarray:
    n_edges = len(route_nodes) - 1
    edge_loads = np.zeros((n_edges, num_goods))
    initial_load = np.zeros(num_goods)
    for i in range(1, len(route_nodes) - 1):
        initial_load += route_nodes[i].demand_delivery
    current_load = np.copy(initial_load)
    for i in range(n_edges):
        edge_loads[i] = np.copy(current_load)
        next_node = route_nodes[i + 1]
        if next_node.idx != 0:
            current_load = current_load - next_node.demand_delivery + next_node.demand_pickup
    return edge_loads


def calculate_fuel_consumption(route_nodes: List[Customer], vehicle: Vehicle, edge_loads: np.ndarray,
                               travel_times: List[float], wait_times: List[float]) -> float:
    total_fuel = 0.0
    n_edges = len(route_nodes) - 1
    for i in range(n_edges):
        u = route_nodes[i]
        v = route_nodes[i + 1]
        dist = euclidean_distance((u.x, u.y), (v.x, v.y))
        total_weight = np.sum(edge_loads[i])
        t_ijk = travel_times[i]
        wt_j = wait_times[i + 1]
        s_j = v.stime
        fc_drive = (vehicle.fuelCon_dist + vehicle.fuelCon_increment * total_weight) * dist
        fc_idle = vehicle.fuelCon_idle * (wt_j + s_j)
        fc_refrig = vehicle.fuelCon_cool * (t_ijk + vehicle.compensation_cool * s_j)
        total_fuel += (fc_drive + fc_idle + fc_refrig)
    return total_fuel


def calculate_route_cost(route_nodes: List[Customer], vehicle: Vehicle, problem: ProblemDate) -> float:
    if len(route_nodes) <= 2: return 0.0
    travel_times = calculate_robust_travel_time(route_nodes, vehicle, problem)
    at, wt, lt = calculate_time_windows(route_nodes, travel_times)
    num_goods = len(problem.goods)
    edge_loads = get_route_edge_loads(route_nodes, num_goods)
    total_fuel = calculate_fuel_consumption(route_nodes, vehicle, edge_loads, travel_times, wt)

    cost = problem.Cost_fixed
    cost += problem.Cost_fuel * total_fuel
    total_time = lt[-1] - at[0]
    cost += problem.Cost_salary * total_time
    num_customers = len(route_nodes) - 2
    cost += problem.Cost_load * num_customers

    for i in range(1, len(route_nodes) - 1):
        node = route_nodes[i]
        if at[i] < node.ltime: cost += problem.Cost_early * (node.ltime - at[i])
        if at[i] > node.rtime: cost += problem.Cost_late * (at[i] - node.rtime)
        for g in range(num_goods):
            good_obj = problem.goods[g]
            demand_amt = node.demand_delivery[g] + node.demand_pickup[g]
            cost += good_obj.value_good * good_obj.rate_extra * demand_amt * node.stime

    for i in range(len(route_nodes) - 1):
        for g in range(num_goods):
            good_obj = problem.goods[g]
            load_g = edge_loads[i, g]
            time_exposure = travel_times[i] + wt[i + 1] + route_nodes[i + 1].stime
            cost += good_obj.value_good * good_obj.rate_cargo * load_g * time_exposure
    return cost


def calculate_objective_function(solution: Solution, problem: ProblemDate) -> Tuple[float, dict, float, float]:
    z1_fixed = z2_fuel = z3_salary = z4_load = z5_damage_transit = z6_damage_load = z7_penalty_time = 0.0
    time_deviations = []
    sensitivities = []
    workload_matrix = []
    num_goods = len(problem.goods)

    for route in solution.routes:
        if len(route.customers) == 0: continue
        route_nodes = [problem.depot] + route.customers + [problem.depot]
        vehicle = route.vehicle
        travel_times = calculate_robust_travel_time(route_nodes, vehicle, problem)
        at, wt, lt = calculate_time_windows(route_nodes, travel_times)
        edge_loads = get_route_edge_loads(route_nodes, num_goods)

        z1_fixed += problem.Cost_fixed
        route_fuel = calculate_fuel_consumption(route_nodes, vehicle, edge_loads, travel_times, wt)
        z2_fuel += problem.Cost_fuel * route_fuel
        T_k = lt[-1] - at[0]
        z3_salary += problem.Cost_salary * T_k
        num_customers = len(route.customers)
        z4_load += problem.Cost_load * num_customers

        W_k = 0.0
        D_k = 0.0
        for i, cus in enumerate(route.customers):
            idx = i + 1
            arrive_t = at[idx]
            if arrive_t < cus.ltime:
                dt = cus.ltime - arrive_t
                z7_penalty_time += problem.Cost_early * dt
            elif arrive_t > cus.rtime:
                dt = arrive_t - cus.rtime
                z7_penalty_time += problem.Cost_late * dt
            else:
                dt = 0.0
            time_deviations.append(dt)
            gamma_i = float(problem.cus_sensitivity_matrix[cus.idx - 1, 0])
            sensitivities.append(gamma_i)
            for g_idx in range(num_goods):
                good_obj = problem.goods[g_idx]
                amt = cus.demand_delivery[g_idx] + cus.demand_pickup[g_idx]
                z6_damage_load += good_obj.value_good * good_obj.rate_extra * amt * cus.stime
                W_k += amt * good_obj.weight_wl * good_obj.factor_time
                D_k += amt * good_obj.factor_difficult
        workload_matrix.append([T_k, W_k, D_k])

        for i in range(len(route_nodes) - 1):
            for g_idx in range(num_goods):
                good_obj = problem.goods[g_idx]
                load_g = edge_loads[i, g_idx]
                time_exposure = travel_times[i] + wt[i + 1] + route_nodes[i + 1].stime
                z5_damage_transit += good_obj.value_good * good_obj.rate_cargo * load_g * time_exposure

    ser_i_list = []
    for dt, gamma in zip(time_deviations, sensitivities):
        ser_i = math.exp(-gamma * dt)
        ser_i_list.append(ser_i)

    sum_ser = sum(ser_i_list)
    sum_sq_ser = sum(s * s for s in ser_i_list)
    cus_num = len(problem.customers)

    if sum_sq_ser > 1e-8:
        FI_time = (sum_ser ** 2) / (cus_num * sum_sq_ser)
    else:
        FI_time = 1.0 / cus_num if cus_num > 0 else 1.0

    p = len(workload_matrix)
    if p <= 1:
        FI_workload = 1.0
    else:
        Y = np.array(workload_matrix)
        M = np.zeros_like(Y)
        for j in range(Y.shape[1]):
            std_val = np.std(Y[:, j], ddof=1)
            if std_val > 1e-8:
                M[:, j] = (Y[:, j] - np.mean(Y[:, j])) / std_val
            else:
                M[:, j] = 0.0
        Sigma_inv = np.linalg.pinv(np.cov(M, rowvar=False))
        m_star, m_minus = np.max(M, axis=0), np.min(M, axis=0)

        C_k_list = []
        for k in range(p):
            diff_s, diff_m = M[k, :] - m_star, M[k, :] - m_minus
            d_s = np.sqrt(max(0, diff_s.T @ Sigma_inv @ diff_s))
            d_m = np.sqrt(max(0, diff_m.T @ Sigma_inv @ diff_m))
            C_k_list.append(d_m / (d_s + d_m) if (d_s + d_m) > 1e-8 else 0.5)

        sum_sq_C = sum(c * c for c in C_k_list)
        FI_workload = (sum(C_k_list) ** 2) / (p * sum_sq_C) if sum_sq_C > 1e-8 else 1.0

    z8_penalty_unfair_time = problem.Cost_unfair_time * (1 - FI_time)
    z9_penalty_unfair_work = problem.Cost_unfair_work * (1 - FI_workload)
    z10_penalty_unassigned = len(solution.unassigned) * 100000.0

    base_cost = z1_fixed + z2_fuel + z3_salary + z4_load + z5_damage_transit + z6_damage_load + z7_penalty_time
    total_system_cost = base_cost + z8_penalty_unfair_time + z9_penalty_unfair_work + z10_penalty_unassigned

    cost_breakdown = {
        "z1_fixed": z1_fixed, "z2_fuel": z2_fuel, "z3_salary": z3_salary,
        "z4_load": z4_load, "z5_damage_transit": z5_damage_transit, "z6_damage_load": z6_damage_load,
        "z7_penalty_time": z7_penalty_time, "z8_penalty_unfair_time": z8_penalty_unfair_time,
        "z9_penalty_unfair_work": z9_penalty_unfair_work, "z10_penalty_unassigned": z10_penalty_unassigned,
        "base_cost": base_cost
    }
    return total_system_cost, cost_breakdown, FI_time, FI_workload


def check_hard_constraints(route_nodes: List[Customer], vehicle: Vehicle, problem: ProblemDate) -> bool:
    if len(route_nodes) <= 2: return True
    num_goods = len(problem.goods)
    active_goods = np.zeros(num_goods, dtype=bool)
    for i in range(1, len(route_nodes) - 1):
        node = route_nodes[i]
        active_goods |= (node.demand_delivery > 0)
        active_goods |= (node.demand_pickup > 0)

    for g in range(num_goods):
        if active_goods[g]:
            if problem.vehicle_approval_matrix[vehicle.idx - 1, g] == 0:
                return False

    for g1 in range(num_goods):
        if active_goods[g1]:
            for g2 in range(g1 + 1, num_goods):
                if active_goods[g2]:
                    if problem.good_conflict_matrix[g1, g2] == 1:
                        return False

    edge_loads = get_route_edge_loads(route_nodes, num_goods)
    for i in range(len(edge_loads)):
        total_weight = np.sum(edge_loads[i])
        if total_weight > vehicle.load_max: return False

    travel_times = calculate_robust_travel_time(route_nodes, vehicle, problem)
    at, wt, lt = calculate_time_windows(route_nodes, travel_times)
    total_fuel = calculate_fuel_consumption(route_nodes, vehicle, edge_loads, travel_times, wt)
    if total_fuel > vehicle.fuel_tank: return False

    return True


def generate_initial_solution(problem: ProblemDate) -> Solution:
    solution = Solution()
    unassigned = list(problem.customers)
    available_vehicles = list(problem.vehicles)

    while unassigned:
        best_cost_increase = float('inf')
        best_customer = None
        best_route_idx = -1
        best_insert_pos = -1

        for c_idx, customer in enumerate(unassigned):
            for r_idx, route in enumerate(solution.routes):
                for pos in range(1, len(route.customers) + 2):
                    temp_nodes = [problem.depot] + route.customers.copy() + [problem.depot]
                    temp_nodes.insert(pos, customer)
                    if check_hard_constraints(temp_nodes, route.vehicle, problem):
                        new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
                        old_nodes = [problem.depot] + route.customers + [problem.depot]
                        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
                        cost_increase = new_cost - old_cost
                        if cost_increase < best_cost_increase:
                            best_cost_increase = cost_increase
                            best_customer = customer
                            best_route_idx = r_idx
                            best_insert_pos = pos

        for v in available_vehicles:
            for customer in unassigned:
                temp_nodes = [problem.depot, customer, problem.depot]
                if check_hard_constraints(temp_nodes, v, problem):
                    cost_increase = calculate_route_cost(temp_nodes, v, problem)
                    if cost_increase < best_cost_increase:
                        best_cost_increase = cost_increase
                        best_customer = customer
                        best_route_idx = -1
                        best_insert_pos = -1
                        best_vehicle = v

        if best_customer is not None:
            if best_route_idx == -1:
                new_route = Route(vehicle=best_vehicle, customers=[best_customer])
                solution.routes.append(new_route)
                available_vehicles.remove(best_vehicle)
            else:
                solution.routes[best_route_idx].customers.insert(best_insert_pos - 1, best_customer)
            unassigned.remove(best_customer)
        else:
            solution.unassigned.extend(unassigned)
            break

    solution.total_cost = 0.0
    for route in solution.routes:
        route_nodes = [problem.depot] + route.customers + [problem.depot]
        solution.total_cost += calculate_route_cost(route_nodes, route.vehicle, problem)
    return solution


# =====================
# ALNS算子库 (保持不变)
# =====================
def random_removal(solution: Solution, num_to_remove: int, problem: ProblemDate) -> Solution:
    new_solution = copy.deepcopy(solution)
    all_served_customers = []
    for route in new_solution.routes: all_served_customers.extend(route.customers)
    q = min(num_to_remove, len(all_served_customers))
    if q <= 0: return new_solution
    removed_customers = random.sample(all_served_customers, q)
    removed_ids = set(c.idx for c in removed_customers)
    for route in new_solution.routes:
        route.customers = [c for c in route.customers if c.idx not in removed_ids]
    new_solution.unassigned.extend(removed_customers)
    new_solution.routes = [r for r in new_solution.routes if len(r.customers) > 0]
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def worst_removal(solution: Solution, num_to_remove: int, problem: ProblemDate, p: float = 3.0) -> Solution:
    new_solution = copy.deepcopy(solution)
    marginal_costs = []
    for route in new_solution.routes:
        if len(route.customers) == 0: continue
        old_nodes = [problem.depot] + route.customers + [problem.depot]
        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
        for c_idx, cus in enumerate(route.customers):
            temp_customers = route.customers[:c_idx] + route.customers[c_idx + 1:]
            temp_nodes = [problem.depot] + temp_customers + [problem.depot]
            new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
            delta_z = old_cost - new_cost
            marginal_costs.append((cus, delta_z))
    marginal_costs.sort(key=lambda x: x[1], reverse=True)
    candidate_list = [item[0] for item in marginal_costs]
    q = min(num_to_remove, len(candidate_list))
    if q <= 0: return new_solution
    removed_customers = []
    for _ in range(q):
        u = random.random()
        idx = int(len(candidate_list) * (u ** p))
        selected_cus = candidate_list.pop(idx)
        removed_customers.append(selected_cus)
    removed_ids = set(c.idx for c in removed_customers)
    for route in new_solution.routes:
        route.customers = [c for c in route.customers if c.idx not in removed_ids]
    new_solution.unassigned.extend(removed_customers)
    new_solution.routes = [r for r in new_solution.routes if len(r.customers) > 0]
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def shaw_removal(solution: Solution, num_to_remove: int, problem: ProblemDate, weights=(0.4, 0.2, 0.2, 0.2),
                 p=3.0) -> Solution:
    new_solution = copy.deepcopy(solution)
    available_customers = []
    cus_to_route = {}
    for r_idx, route in enumerate(new_solution.routes):
        for cus in route.customers:
            available_customers.append(cus)
            cus_to_route[cus.idx] = r_idx
    q = min(num_to_remove, len(available_customers))
    if q <= 0: return new_solution
    removed_customers = []
    first_cus = random.choice(available_customers)
    removed_customers.append(first_cus)
    available_customers.remove(first_cus)
    while len(removed_customers) < q:
        cus_i = random.choice(removed_customers)
        relatedness_list = []
        for cus_j in available_customers:
            dist_ij = problem.distance_matrix[cus_i.idx, cus_j.idx]
            diff_delivery = np.sum(np.abs(cus_i.demand_delivery - cus_j.demand_delivery))
            diff_pickup = np.sum(np.abs(cus_i.demand_pickup - cus_j.demand_pickup))
            l_ij = -1.0 if cus_to_route[cus_i.idx] == cus_to_route[cus_j.idx] else 0.0
            R_ij = weights[0] * dist_ij + weights[1] * diff_delivery + weights[2] * diff_pickup + weights[3] * l_ij
            relatedness_list.append((cus_j, R_ij))
        relatedness_list.sort(key=lambda x: x[1])
        candidate_list = [item[0] for item in relatedness_list]
        u = random.random()
        idx = int(len(candidate_list) * (u ** p))
        selected_cus = candidate_list[idx]
        removed_customers.append(selected_cus)
        available_customers.remove(selected_cus)
    removed_ids = set(c.idx for c in removed_customers)
    for route in new_solution.routes:
        route.customers = [c for c in route.customers if c.idx not in removed_ids]
    new_solution.unassigned.extend(removed_customers)
    new_solution.routes = [r for r in new_solution.routes if len(r.customers) > 0]
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def continuous_segment_removal(solution: Solution, num_to_remove: int, problem: ProblemDate, L_min=2,
                               L_max=5) -> Solution:
    new_solution = copy.deepcopy(solution)
    total_assigned = sum(len(route.customers) for route in new_solution.routes)
    q = min(num_to_remove, total_assigned)
    if q <= 0: return new_solution
    removed_customers = []
    remaining_to_remove = q
    while remaining_to_remove > 0:
        valid_routes = [r for r in new_solution.routes if len(r.customers) > 0]
        if not valid_routes: break
        route_k = random.choice(valid_routes)
        n_k = len(route_k.customers)
        current_L_max = min(L_max, n_k, remaining_to_remove)
        L_s = current_L_max if current_L_max < L_min else random.randint(L_min, current_L_max)
        start_idx = random.randint(0, n_k - L_s)
        segment_customers = route_k.customers[start_idx: start_idx + L_s]
        removed_customers.extend(segment_customers)
        route_k.customers = route_k.customers[:start_idx] + route_k.customers[start_idx + L_s:]
        remaining_to_remove -= L_s
    new_solution.unassigned.extend(removed_customers)
    new_solution.routes = [r for r in new_solution.routes if len(r.customers) > 0]
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def greedy_insertion(solution: Solution, problem: ProblemDate) -> Solution:
    new_solution = copy.deepcopy(solution)
    used_vehicle_ids = [id(r.vehicle) for r in new_solution.routes]
    available_vehicles = [v for v in problem.vehicles if id(v) not in used_vehicle_ids]
    while new_solution.unassigned:
        best_cost_increase = float('inf')
        best_customer_idx = -1
        best_route_idx = -1
        best_insert_pos = -1
        best_vehicle = None
        for c_idx, customer in enumerate(new_solution.unassigned):
            for r_idx, route in enumerate(new_solution.routes):
                for pos in range(1, len(route.customers) + 1):
                    temp_nodes = [problem.depot] + route.customers.copy() + [problem.depot]
                    temp_nodes.insert(pos, customer)
                    if check_hard_constraints(temp_nodes, route.vehicle, problem):
                        new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
                        old_nodes = [problem.depot] + route.customers + [problem.depot]
                        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
                        cost_increase = new_cost - old_cost
                        if cost_increase < best_cost_increase:
                            best_cost_increase = cost_increase
                            best_customer_idx = c_idx
                            best_route_idx = r_idx
                            best_insert_pos = pos
            for v in available_vehicles:
                temp_nodes = [problem.depot, customer, problem.depot]
                if check_hard_constraints(temp_nodes, v, problem):
                    cost_increase = calculate_route_cost(temp_nodes, v, problem)
                    if cost_increase < best_cost_increase:
                        best_cost_increase = cost_increase
                        best_customer_idx = c_idx
                        best_route_idx = -1
                        best_insert_pos = -1
                        best_vehicle = v
        if best_customer_idx != -1:
            best_customer = new_solution.unassigned.pop(best_customer_idx)
            if best_route_idx == -1:
                new_route = Route(vehicle=best_vehicle, customers=[best_customer])
                new_solution.routes.append(new_route)
                available_vehicles.remove(best_vehicle)
            else:
                new_solution.routes[best_route_idx].customers.insert(best_insert_pos - 1, best_customer)
        else:
            break
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def regret_k_insertion(solution: Solution, problem: ProblemDate, k: int = 2) -> Solution:
    new_solution = copy.deepcopy(solution)
    used_vehicle_ids = [id(r.vehicle) for r in new_solution.routes]
    available_vehicles = [v for v in problem.vehicles if id(v) not in used_vehicle_ids]
    while new_solution.unassigned:
        best_regret_value = -float('inf')
        best_customer_idx = -1
        best_insertion_action = None
        for c_idx, customer in enumerate(new_solution.unassigned):
            feasible_insertions = []
            for r_idx, route in enumerate(new_solution.routes):
                for pos in range(1, len(route.customers) + 1):
                    temp_nodes = [problem.depot] + route.customers.copy() + [problem.depot]
                    temp_nodes.insert(pos, customer)
                    if check_hard_constraints(temp_nodes, route.vehicle, problem):
                        new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
                        old_nodes = [problem.depot] + route.customers + [problem.depot]
                        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
                        feasible_insertions.append(
                            {'cost_increase': new_cost - old_cost, 'r_idx': r_idx, 'pos': pos, 'vehicle': None})
            for v in available_vehicles:
                temp_nodes = [problem.depot, customer, problem.depot]
                if check_hard_constraints(temp_nodes, v, problem):
                    cost_increase = calculate_route_cost(temp_nodes, v, problem)
                    feasible_insertions.append({'cost_increase': cost_increase, 'r_idx': -1, 'pos': -1, 'vehicle': v})
            if not feasible_insertions: continue
            feasible_insertions.sort(key=lambda x: x['cost_increase'])
            regret_val = 0.0
            actual_k = min(k, len(feasible_insertions))
            best_cost = feasible_insertions[0]['cost_increase']
            if actual_k == 1:
                regret_val = float('inf')
            else:
                for j in range(1, actual_k): regret_val += (feasible_insertions[j]['cost_increase'] - best_cost)
            if regret_val > best_regret_value:
                best_regret_value = regret_val
                best_customer_idx = c_idx
                best_insertion_action = feasible_insertions[0]
        if best_customer_idx != -1:
            best_customer = new_solution.unassigned.pop(best_customer_idx)
            r_idx = best_insertion_action['r_idx']
            if r_idx == -1:
                v = best_insertion_action['vehicle']
                new_route = Route(vehicle=v, customers=[best_customer])
                new_solution.routes.append(new_route)
                available_vehicles.remove(v)
            else:
                pos = best_insertion_action['pos']
                new_solution.routes[r_idx].customers.insert(pos - 1, best_customer)
        else:
            break
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def grasp_insertion(solution: Solution, problem: ProblemDate, alpha: float = 0.3) -> Solution:
    new_solution = copy.deepcopy(solution)
    used_vehicle_ids = [id(r.vehicle) for r in new_solution.routes]
    available_vehicles = [v for v in problem.vehicles if id(v) not in used_vehicle_ids]
    while new_solution.unassigned:
        all_feasible_insertions = []
        for c_idx, customer in enumerate(new_solution.unassigned):
            for r_idx, route in enumerate(new_solution.routes):
                for pos in range(1, len(route.customers) + 1):
                    temp_nodes = [problem.depot] + route.customers.copy() + [problem.depot]
                    temp_nodes.insert(pos, customer)
                    if check_hard_constraints(temp_nodes, route.vehicle, problem):
                        new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
                        old_nodes = [problem.depot] + route.customers + [problem.depot]
                        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
                        all_feasible_insertions.append(
                            {'c_idx': c_idx, 'cost_increase': new_cost - old_cost, 'r_idx': r_idx, 'pos': pos,
                             'vehicle': None})
            for v in available_vehicles:
                temp_nodes = [problem.depot, customer, problem.depot]
                if check_hard_constraints(temp_nodes, v, problem):
                    cost_increase = calculate_route_cost(temp_nodes, v, problem)
                    all_feasible_insertions.append(
                        {'c_idx': c_idx, 'cost_increase': cost_increase, 'r_idx': -1, 'pos': -1, 'vehicle': v})
        if not all_feasible_insertions: break
        costs = [item['cost_increase'] for item in all_feasible_insertions]
        Z_min, Z_max = min(costs), max(costs)
        Z_th = Z_min + alpha * (Z_max - Z_min)
        RCL = [item for item in all_feasible_insertions if item['cost_increase'] <= Z_th]
        selected_action = random.choice(RCL)
        best_customer = new_solution.unassigned.pop(selected_action['c_idx'])
        r_idx = selected_action['r_idx']
        if r_idx == -1:
            v = selected_action['vehicle']
            new_route = Route(vehicle=v, customers=[best_customer])
            new_solution.routes.append(new_route)
            available_vehicles.remove(v)
        else:
            pos = selected_action['pos']
            new_solution.routes[r_idx].customers.insert(pos - 1, best_customer)
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


def noise_greedy_insertion(solution: Solution, problem: ProblemDate, eta: float = 0.1) -> Solution:
    new_solution = copy.deepcopy(solution)
    used_vehicle_ids = [id(r.vehicle) for r in new_solution.routes]
    available_vehicles = [v for v in problem.vehicles if id(v) not in used_vehicle_ids]
    while new_solution.unassigned:
        best_noisy_cost = float('inf')
        best_customer_idx = -1
        best_route_idx = -1
        best_insert_pos = -1
        best_vehicle = None
        for c_idx, customer in enumerate(new_solution.unassigned):
            for r_idx, route in enumerate(new_solution.routes):
                for pos in range(1, len(route.customers) + 1):
                    temp_nodes = [problem.depot] + route.customers.copy() + [problem.depot]
                    temp_nodes.insert(pos, customer)
                    if check_hard_constraints(temp_nodes, route.vehicle, problem):
                        new_cost = calculate_route_cost(temp_nodes, route.vehicle, problem)
                        old_nodes = [problem.depot] + route.customers + [problem.depot]
                        old_cost = calculate_route_cost(old_nodes, route.vehicle, problem)
                        real_cost_increase = new_cost - old_cost
                        mu_noise = random.uniform(-eta, eta)
                        noisy_cost_increase = real_cost_increase * (1 + mu_noise)
                        if noisy_cost_increase < best_noisy_cost:
                            best_noisy_cost = noisy_cost_increase
                            best_customer_idx = c_idx
                            best_route_idx = r_idx
                            best_insert_pos = pos
            for v in available_vehicles:
                temp_nodes = [problem.depot, customer, problem.depot]
                if check_hard_constraints(temp_nodes, v, problem):
                    real_cost_increase = calculate_route_cost(temp_nodes, v, problem)
                    mu_noise = random.uniform(-eta, eta)
                    noisy_cost_increase = real_cost_increase * (1 + mu_noise)
                    if noisy_cost_increase < best_noisy_cost:
                        best_noisy_cost = noisy_cost_increase
                        best_customer_idx = c_idx
                        best_route_idx = -1
                        best_insert_pos = -1
                        best_vehicle = v
        if best_customer_idx != -1:
            best_customer = new_solution.unassigned.pop(best_customer_idx)
            if best_route_idx == -1:
                new_route = Route(vehicle=best_vehicle, customers=[best_customer])
                new_solution.routes.append(new_route)
                available_vehicles.remove(best_vehicle)
            else:
                new_solution.routes[best_route_idx].customers.insert(best_insert_pos - 1, best_customer)
        else:
            break
    new_solution.total_cost, _, _, _ = calculate_objective_function(new_solution, problem)
    return new_solution


# =====================
# 环境交互逻辑
# =====================
DESTROY_OPERATORS = [random_removal, worst_removal, shaw_removal, continuous_segment_removal]
REPAIR_OPERATORS = [greedy_insertion, regret_k_insertion, grasp_insertion, noise_greedy_insertion]


def env_step(current_solution: Solution, best_solution: Solution, action: Tuple[int, int], problem: ProblemDate,
             T_t: float, current_iter: int, max_iter: int) -> Tuple[Solution, Solution, float, bool]:
    des_idx, rep_idx = action
    destroy_op = DESTROY_OPERATORS[des_idx]
    repair_op = REPAIR_OPERATORS[rep_idx]
    total_customers = len(problem.customers)
    q_min = max(2, int(total_customers * 0.10))
    q_max_initial = max(4, int(total_customers * 0.40))
    q_max_t = q_min + int((q_max_initial - q_min) * (current_iter / max_iter))
    q = random.randint(q_min, q_max_t)

    destroyed_solution = destroy_op(current_solution, q, problem)
    candidate_solution = repair_op(destroyed_solution, problem)

    Z_candidate = candidate_solution.total_cost
    Z_current = current_solution.total_cost
    Z_best = best_solution.total_cost
    tau_1, tau_2, tau_3, tau_4 = 100.0, 50.0, 10.0, -10.0

    R_t = 0.0
    next_solution = current_solution
    is_global_best_updated = False

    if Z_candidate < Z_best:
        next_solution, best_solution, is_global_best_updated, R_t = candidate_solution, candidate_solution, True, tau_1
    elif Z_candidate < Z_current:
        next_solution, R_t = candidate_solution, tau_2
    else:
        delta_Z = Z_candidate - Z_current
        P_accept = 0.0 if T_t <= 1e-8 else (math.exp(-delta_Z / T_t) if delta_Z < 700 else 0)
        if random.random() < P_accept:
            next_solution, R_t = candidate_solution, tau_3
        else:
            next_solution, R_t = current_solution, tau_4
    return next_solution, best_solution, R_t, is_global_best_updated


def plot_best_routes(solution: Solution, problem: ProblemDate, run_id: int, save_dir: str):
    plt.figure(figsize=(12, 10))
    plt.scatter(problem.depot.x, problem.depot.y, c='red', marker='*', s=300, label='Depot (0)', zorder=5)
    for cus in problem.customers:
        plt.scatter(cus.x, cus.y, c='black', marker='o', s=30, zorder=4)
        plt.text(cus.x + 0.5, cus.y + 0.5, str(cus.idx), fontsize=9)
    colors = plt.cm.tab20.colors
    for idx, route in enumerate(solution.routes):
        color = colors[idx % len(colors)]
        route_nodes = [problem.depot] + route.customers + [problem.depot]
        xs = [n.x for n in route_nodes]
        ys = [n.y for n in route_nodes]
        plt.plot(xs, ys, color=color, linewidth=2, marker='o', markersize=4,
                 label=f'Route {idx + 1} (Veh Type {route.vehicle.idx})')
    plt.title(f'Run {run_id} - Best Delivery Routes (T-ALNS)\nTotal Cost: {solution.total_cost:.2f}', fontsize=16)
    plt.xlabel('X Coordinate', fontsize=12)
    plt.ylabel('Y Coordinate', fontsize=12)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    save_path = os.path.join(save_dir, f'Run_{run_id:02d}_Routes.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def load_problem() -> Optional[ProblemDate]:
    # --- 加载逻辑保持原样 ---
    time_conversion = 1.0 / 60.0
    num_per_type = 10
    temp_data1 = pd.read_excel('第四篇算例.xlsx', sheet_name='R100', header=0, usecols="B:N").dropna(how='all')
    temp_data2 = pd.read_excel('最大拥挤系数.xlsx', sheet_name='100', header=None, usecols="A:CW").dropna(how='all')
    gamma_k = 1648.78699674154
    temp_data3 = pd.read_excel('商品与车队.xlsx', sheet_name='商品品类参数', header=0, usecols="B:G").dropna(how='all')
    temp_data4 = pd.read_excel('商品与车队.xlsx', sheet_name='商品冲突矩阵', header=0, usecols="B:I").dropna(how='all')
    temp_data5 = pd.read_excel('商品与车队.xlsx', sheet_name='异质车队配置', header=0, usecols="B:I").dropna(how='all')
    temp_data6 = pd.read_excel('商品与车队.xlsx', sheet_name='车型资质方案', header=0, usecols="B:I").dropna(how='all')
    temp_data7 = pd.read_excel('客户时间敏感系数.xlsx', sheet_name='100', header=None, usecols="A").dropna(how='all')

    node_data, road_confac, good_type = temp_data1.values, temp_data2.values, temp_data3.values
    good_conflict, vehicle_config = temp_data4.values, temp_data5.values
    vehicle_approval, cus_sensitivity = temp_data6.values, temp_data7.values

    city_position = node_data[:, 0:2].astype(float)
    ltime, rtime, stime = node_data[:, 10].astype(float) * time_conversion, node_data[:, 11].astype(
        float) * time_conversion, node_data[:, 12].astype(float) * time_conversion
    demands = node_data[:, 2:10].astype(float)

    depot_d_delivery = np.array([demands[0, 0], demands[0, 1], 0, demands[0, 3], 0, demands[0, 5], demands[0, 6], 0])
    depot_d_pickup = np.array([0, 0, demands[0, 2], 0, demands[0, 4], 0, 0, demands[0, 7]])
    depot = Customer(idx=0, x=city_position[0, 0], y=city_position[0, 1], demand_delivery=depot_d_delivery,
                     demand_pickup=depot_d_pickup, ltime=ltime[0], rtime=rtime[0], stime=stime[0])

    customers = []
    cus_num = city_position.shape[0] - 1
    for i in range(cus_num):
        j = i + 1
        d_delivery = np.array([demands[j, 0], demands[j, 1], 0, demands[j, 3], 0, demands[j, 5], demands[j, 6], 0])
        d_pickup = np.array([0, 0, demands[j, 2], 0, demands[j, 4], 0, 0, demands[j, 7]])
        customers.append(Customer(idx=j, x=city_position[j, 0], y=city_position[j, 1], demand_delivery=d_delivery,
                                  demand_pickup=d_pickup, ltime=ltime[j], rtime=rtime[j], stime=stime[j]))

    vehicles = []
    for i in range(vehicle_config.shape[0]):
        for _ in range(num_per_type):
            vehicles.append(Vehicle(idx=i + 1, v_standard=vehicle_config[i, 0], load_max=vehicle_config[i, 1],
                                    fuel_tank=vehicle_config[i, 2], fuelCon_dist=vehicle_config[i, 3],
                                    fuelCon_increment=vehicle_config[i, 4], fuelCon_idle=vehicle_config[i, 5],
                                    fuelCon_cool=vehicle_config[i, 6], compensation_cool=vehicle_config[i, 7]))

    goods = []
    for i in range(good_type.shape[0]):
        goods.append(Good(idx=i + 1, value_good=good_type[i, 0], rate_cargo=good_type[i, 1], rate_extra=good_type[i, 2],
                          weight_wl=good_type[i, 3], factor_time=good_type[i, 4], factor_difficult=good_type[i, 5]))

    distance_matrix = build_distance_matrix(depot, customers)
    return ProblemDate(depot=depot, customers=customers, vehicles=vehicles, goods=goods,
                       distance_matrix=distance_matrix, roadConFac_matrix=road_confac,
                       good_conflict_matrix=good_conflict, vehicle_approval_matrix=vehicle_approval, gamma_k=gamma_k,
                       cus_sensitivity_matrix=cus_sensitivity, Cost_salary=50, Cost_unfair_time=1000,
                       Cost_unfair_work=1000, Cost_early=0.5, Cost_late=2.5, Cost_load=30, Cost_fixed=200,
                       Cost_fuel=7.5)


# =====================
# 主函数
# =====================
def T_ALNS_Ablation_Run():
    """ 变体3 消融实验主程序：完全剥离深度学习，退化为传统自适应 ALNS """

    # 【修改点】保存路径重命名
    save_dir = "Experiment_Results_T_ALNS"
    os.makedirs(save_dir, exist_ok=True)

    print("正在加载问题数据...")
    problem = load_problem()
    if problem is None: return

    print(f"运行消融变体: T-ALNS (完全剥离深度强化学习模块，退化为传统轮盘赌自适应ALNS)")

    print("正在生成初始解...")
    base_initial_solution = generate_initial_solution(problem)
    total_cost, cost_breakdown, fi_time, fi_workload = calculate_objective_function(base_initial_solution, problem)
    base_initial_solution.total_cost = total_cost

    num_runs = 30
    max_iter = 500
    summary_results = []

    # 【修改点】报表重命名
    excel_path = os.path.join(save_dir, 'T_ALNS_Training_Data.xlsx')
    writer = pd.ExcelWriter(excel_path, engine='openpyxl')
    start_global_time = time.time()

    # 传统 ALNS 的权重自适应学习率
    reaction_factor = 0.1

    for run_id in range(1, num_runs + 1):
        print(f"\n{'=' * 20} 开始第 {run_id}/{num_runs} 次独立运行 (T-ALNS) {'=' * 20}")
        run_start_time = time.time()

        # 重新初始化传统 ALNS 的权重分布
        weights_destroy = [1.0, 1.0, 1.0, 1.0]
        weights_repair = [1.0, 1.0, 1.0, 1.0]

        current_solution = copy.deepcopy(base_initial_solution)
        best_solution = copy.deepcopy(base_initial_solution)

        T_t = 100.0
        cooling_rate = 0.99
        best_found_iter = 0
        run_history = []

        for i_iter in range(1, max_iter + 1):
            iter_start_time = time.time()

            # 【核心剥离点】不使用PPO进行动作采样，改为使用传统 ALNS 的轮盘赌 (Roulette Wheel)
            action_destroy = random.choices(range(4), weights=weights_destroy)[0]
            action_repair = random.choices(range(4), weights=weights_repair)[0]
            action_tuple = (action_destroy, action_repair)

            next_solution, current_best, reward, is_new_best = env_step(
                current_solution, best_solution, action_tuple, problem, T_t, i_iter, max_iter
            )

            if is_new_best:
                best_solution = current_best
                best_found_iter = i_iter

            # 【核心剥离点】不再将经验存入 PPO 经验池，而是通过传统方式更新算子选择权重
            # 为防止 ALNS 奖励值为负导致轮盘赌报错，设立最小权重下限 0.1
            weights_destroy[action_destroy] = max(0.1, (1 - reaction_factor) * weights_destroy[
                action_destroy] + reaction_factor * reward)
            weights_repair[action_repair] = max(0.1, (1 - reaction_factor) * weights_repair[
                action_repair] + reaction_factor * reward)

            current_solution = next_solution

            if i_iter % 10 == 0 or is_new_best:
                print(
                    f"变体3 [{run_id}/{num_runs}] | 迭代 [{i_iter}/{max_iter}] | 温度: {T_t:.2f} | 动作: D{action_tuple[0]}-R{action_tuple[1]} "
                    f"| 奖励: {reward:>6.1f} | 成本: {current_solution.total_cost:.2f} | 最优: {best_solution.total_cost:.2f}" + (
                        " [破记录!]" if is_new_best else ""))

            T_t = T_t * cooling_rate

            iter_end_time = time.time()
            _, cost_breakdown, current_fi_time, current_fi_workload = calculate_objective_function(current_solution,
                                                                                                   problem)

            run_history.append({
                '迭代次数': i_iter,
                '当前温度': T_t,
                '破坏算子索引': action_tuple[0],
                '修复算子索引': action_tuple[1],
                '获得奖励': reward,
                '是否破纪录': is_new_best,
                '当前解总成本': current_solution.total_cost,
                '历史最优总成本': best_solution.total_cost,
                '车辆固定成本 (z1)': cost_breakdown.get('z1_fixed', 0),
                '未分配拒载惩罚(z10)': cost_breakdown.get('z10_penalty_unassigned', 0),
                '服务时间公平性指数': current_fi_time,
                '工作负荷公平性指数': current_fi_workload,
                '本代运行耗时(秒)': iter_end_time - iter_start_time
            })

        run_end_time = time.time()
        total_run_time = run_end_time - run_start_time

        vehicle_types = [r.vehicle.idx for r in best_solution.routes]
        total_vehicles = len(vehicle_types)
        vehicle_counts = {f'车型_{t}': vehicle_types.count(t) for t in set(vehicle_types)}
        unassigned_count = len(best_solution.unassigned)

        _, final_breakdown, final_fi_time, final_fi_workload = calculate_objective_function(best_solution, problem)
        des_counts = {f'破坏算子_{i}': sum(1 for h in run_history if h['破坏算子索引'] == i) for i in range(4)}
        rep_counts = {f'修复算子_{i}': sum(1 for h in run_history if h['修复算子索引'] == i) for i in range(4)}

        summary_results.append({
            '独立运行编号': run_id,
            '总运行耗时(秒)': total_run_time,
            '获取最优解的代数': best_found_iter,
            '最终最优总成本': best_solution.total_cost,
            '派车总数': total_vehicles,
            '各车型派车明细': str(vehicle_counts),
            '未分配客户节点数': unassigned_count,
            '破坏算子选择频次': str(des_counts),
            '修复算子选择频次': str(rep_counts),
            '最终拒载惩罚': final_breakdown.get('z10_penalty_unassigned', 0),
        })

        plot_best_routes(best_solution, problem, run_id, save_dir)
        pd.DataFrame(run_history).to_excel(writer, sheet_name=f'第_{run_id}次运行明细', index=False)
        print(f">>> 第 {run_id} 次实验结束，最佳成本: {best_solution.total_cost:.2f}，耗时: {total_run_time:.2f} 秒\n")

    pd.DataFrame(summary_results).to_excel(writer, sheet_name='全部30次宏观数据汇总', index=False)
    writer.close()
    print(f"\n变体3 消融实验总计耗时: {(time.time() - start_global_time) / 60:.2f} 分钟")


if __name__ == '__main__':
    T_ALNS_Ablation_Run()