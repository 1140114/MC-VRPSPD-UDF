"""
对比基准算法 4：端到端深度强化学习模型 (End-to-End DRL)
流派：纯数据驱动的构造性神经网络。
目的：证明在极度复杂的 MC-VRPSPD 约束下，纯神经网络构造解极易失效，
      从而反向论证 DSTR-ALNS (神经网络 + 运筹学算子) 灰盒架构的绝对优势。
"""
import os
import time
import copy
import math
import random
import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

# ==========================================
# 核心跨文件导入 (复用环境与评估函数)
# ==========================================
from a import (
    load_problem,
    calculate_objective_function,
    check_hard_constraints,
    plot_best_routes,
    Solution, ProblemDate, Route, Customer
)


# ==========================================
# 1. 端到端策略网络 (End-to-End Policy Network)
# ==========================================
class E2EConstructiveNetwork(nn.Module):
    """
    简化的端到端构造网络：输入当前节点特征与候选节点特征，输出下一步访问节点的概率分布
    """

    def __init__(self, input_dim=22, hidden_dim=128):
        super(E2EConstructiveNetwork, self).__init__()
        self.node_embed = nn.Linear(input_dim, hidden_dim)
        # 评分网络：结合当前节点状态和候选节点状态，输出一个 Logit 分数
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def extract_features(self, cus, problem):
        """ 将节点数据转换为 22 维特征向量 """
        if cus == problem.depot:
            feats = [cus.x, cus.y, 0.0, float(max(c.rtime for c in problem.customers)), 0.0]
            dels, picks = [0.0] * 8, [0.0] * 8
        else:
            feats = [cus.x, cus.y, cus.ltime, cus.rtime, cus.stime]
            dels = list(cus.demand_delivery)
            picks = list(cus.demand_pickup)

        # 补齐至 22 维 (5个基础属性 + 8个配送需求 + 8个揽收需求 + 1个占位)
        vec = feats + dels + picks + [0.0]
        return torch.tensor(vec, dtype=torch.float32)

    def forward(self, current_node, candidate_nodes, problem, device):
        curr_feat = self.extract_features(current_node, problem).to(device)
        curr_emb = self.node_embed(curr_feat)

        cand_feats = torch.stack([self.extract_features(c, problem) for c in candidate_nodes]).to(device)
        cand_embs = self.node_embed(cand_feats)

        # 拼接当前节点与候选节点的特征
        curr_expanded = curr_emb.unsqueeze(0).expand(cand_embs.size(0), -1)
        concat_feats = torch.cat([curr_expanded, cand_embs], dim=1)

        logits = self.scorer(concat_feats).squeeze(-1)
        return logits


# ==========================================
# 2. 端到端构造与环境交互
# ==========================================
def construct_solution_e2e(problem, policy_net, device):
    """ 使用神经网络从零构造一个完整的解 """
    solution = Solution(routes=[], unassigned=[], total_cost=float('inf'))
    unvisited = list(problem.customers)
    available_vehicles = list(problem.vehicles)

    log_probs = []

    # 不断派车，直到客户分配完或没车了
    while unvisited and available_vehicles:
        vehicle = available_vehicles.pop(0)
        route_customers = []
        current_node = problem.depot

        while unvisited:
            # 1. 寻找合法候选节点 (纯端到端最容易卡死在这里，因为硬约束太强)
            valid_candidates = []
            for cus in unvisited:
                # 检查若将 cus 加入当前路径末尾，是否违反容量/冲突/时间窗等硬约束
                temp_nodes = [problem.depot] + route_customers + [cus, problem.depot]
                if check_hard_constraints(temp_nodes, vehicle, problem):
                    valid_candidates.append(cus)

            # 如果没有合法的下一个节点，说明这辆车装满了或被冲突锁死，结束该车的路径
            if not valid_candidates:
                break

            # 2. 神经网络评分与动作采样
            logits = policy_net(current_node, valid_candidates, problem, device)
            dist = Categorical(logits=logits)
            action_idx = dist.sample()

            # 3. 记录对数概率用于 REINFORCE 梯度更新
            log_probs.append(dist.log_prob(action_idx))

            # 4. 执行状态转移
            chosen_cus = valid_candidates[action_idx.item()]
            route_customers.append(chosen_cus)
            unvisited.remove(chosen_cus)
            current_node = chosen_cus

        # 车辆路径结束，存入解中
        if route_customers:
            solution.routes.append(Route(vehicle=vehicle, customers=route_customers))

    # 将剩余塞不进去的节点放入未分配池
    solution.unassigned.extend(unvisited)

    # 防止因计算图问题报错，若是空序列补零
    sum_log_prob = torch.stack(log_probs).sum() if log_probs else torch.tensor(0.0, device=device, requires_grad=True)
    return solution, sum_log_prob


# =====================
# 主流程：端到端 DRL 大循环 (严格对齐输出格式)
# =====================
def run_e2e_drl_experiment():
    save_dir = "Experiment_Results"
    os.makedirs(save_dir, exist_ok=True)

    print("正在加载问题数据 (End-to-End DRL 模式)...")
    problem = load_problem()
    if problem is None: return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前使用计算设备: {device}")

    # 初始化一个虚拟基准解用于提取初始评估报告以对齐格式
    dummy_sol = Solution(routes=[], unassigned=list(problem.customers), total_cost=0.0)
    total_cost, cost_breakdown, fi_time, fi_workload = calculate_objective_function(dummy_sol, problem)

    print("\n--- 初始解评估报告 (E2E起点为空解，拒载惩罚极高) ---")
    print(f"服务时间公平性指数 (FI_time): {fi_time:.4f}")
    print(f"工作负荷公平性指数 (FI_workload): {fi_workload:.4f}")
    print(f"系统物理基础成本 (不包含公平性惩罚): ￥{cost_breakdown.get('base_cost'):.2f}")
    print(f"系统初始总成本 (包含公平性惩罚): ￥{total_cost:.2f}\n")

    num_runs = 30
    max_iter = 500

    summary_results = []
    excel_path = os.path.join(save_dir, 'E2E_DRL_Training_Data.xlsx')
    writer = pd.ExcelWriter(excel_path, engine='openpyxl')
    start_global_time = time.time()

    for run_id in range(1, num_runs + 1):
        print(f"\n{'=' * 20} 开始第 {run_id}/{num_runs} 次独立运行 (End-to-End DRL) {'=' * 20}")
        run_start_time = time.time()

        # 每次运行实例化全新的神经网络和优化器
        policy_net = E2EConstructiveNetwork(input_dim=22, hidden_dim=128).to(device)
        optimizer = optim.Adam(policy_net.parameters(), lr=1e-3)

        best_solution = copy.deepcopy(dummy_sol)
        best_solution.total_cost = float('inf')
        best_found_iter = 0
        run_history = []

        baseline_cost = 0.0  # 用于 REINFORCE 算法的基准线

        for i_iter in range(1, max_iter + 1):
            iter_start_time = time.time()

            # [网络构造与前向传播]
            candidate_solution, sum_log_prob = construct_solution_e2e(problem, policy_net, device)

            # [物理评估]
            Z_candidate, cost_breakdown, current_fi_time, current_fi_workload = calculate_objective_function(
                candidate_solution, problem)
            candidate_solution.total_cost = Z_candidate

            is_new_best = False
            reward_sim = 0.0

            if Z_candidate < best_solution.total_cost:
                best_solution = copy.deepcopy(candidate_solution)
                is_new_best = True
                best_found_iter = i_iter
                reward_sim = 100.0
            else:
                reward_sim = 0.0

            # [网络反向传播与学习] 采用基础的 REINFORCE 策略梯度算法
            if i_iter == 1:
                baseline_cost = Z_candidate

            # 计算优势函数 (若成本比历史均值低，则鼓励该动作)
            advantage = baseline_cost - Z_candidate
            loss = -sum_log_prob * advantage

            optimizer.zero_grad()
            if sum_log_prob.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
                optimizer.step()

            # 平滑更新基准线
            baseline_cost = 0.9 * baseline_cost + 0.1 * Z_candidate

            # [数据采集] 严格对齐
            iter_end_time = time.time()

            run_history.append({
                '迭代次数': i_iter,
                '当前温度': 0.0,
                '破坏算子索引': 'E2E_Network',
                '修复算子索引': 'Construct',
                '获得奖励': reward_sim,
                '是否破纪录': is_new_best,
                '当前解总成本': candidate_solution.total_cost,
                '历史最优总成本': best_solution.total_cost,
                '车辆固定成本 (z1)': cost_breakdown.get('z1_fixed', 0),
                '燃油成本 (z2)': cost_breakdown.get('z2_fuel', 0),
                '工资成本 (z3)': cost_breakdown.get('z3_salary', 0),
                '装卸成本 (z4)': cost_breakdown.get('z4_load', 0),
                '在途货损成本 (z5)': cost_breakdown.get('z5_damage_transit', 0),
                '装卸货损成本 (z6)': cost_breakdown.get('z6_damage_load', 0),
                '时间窗惩罚成本 (z7)': cost_breakdown.get('z7_penalty_time', 0),
                '服务时间不公平惩罚 (z8)': cost_breakdown.get('z8_penalty_unfair_time', 0),
                '工作负荷不公平惩罚 (z9)': cost_breakdown.get('z9_penalty_unfair_work', 0),
                '未分配拒载惩罚(z10)': cost_breakdown.get('z10_penalty_unassigned', 0),
                '服务时间公平性指数': current_fi_time,
                '工作负荷公平性指数': current_fi_workload,
                '本代运行耗时(秒)': iter_end_time - iter_start_time
            })

            if i_iter % 10 == 0 or is_new_best:
                print(f"实验 [{run_id}/{num_runs}] | 迭代 [{i_iter}/{max_iter}] | 构造模式: E2E-DRL "
                      f"| 获得奖励: {reward_sim:>6.1f} | 当前解成本: {candidate_solution.total_cost:.2f} "
                      f"| 历史最优: {best_solution.total_cost:.2f} " + (" [破记录!]" if is_new_best else ""))

        run_end_time = time.time()
        _, final_breakdown, final_fi_time, final_fi_workload = calculate_objective_function(best_solution, problem)

        vehicle_types = [r.vehicle.idx for r in best_solution.routes]
        summary_results.append({
            '独立运行编号': run_id,
            '总运行耗时(秒)': run_end_time - run_start_time,
            '获取最优解的代数': best_found_iter,
            '最终最优总成本': best_solution.total_cost,
            '最终服务时间公平性': final_fi_time,
            '最终工作负荷公平性': final_fi_workload,
            '派车总数': len(vehicle_types),
            '各车型派车明细': str({f'车型_{t}': vehicle_types.count(t) for t in set(vehicle_types)}),
            '未分配客户节点数': len(best_solution.unassigned),
            '破坏算子选择频次': "{'E2E_Network': 500}",
            '修复算子选择频次': "{'Construct': 500}",
            '最终车辆固定成本': final_breakdown.get('z1_fixed', 0),
            '最终燃油成本': final_breakdown.get('z2_fuel', 0),
            '最终总货损成本': final_breakdown.get('z5_damage_transit', 0) + final_breakdown.get('z6_damage_load', 0),
            '最终时间窗惩罚': final_breakdown.get('z7_penalty_time', 0),
            '最终拒载惩罚': final_breakdown.get('z10_penalty_unassigned', 0),
        })

        plot_best_routes(best_solution, problem, run_id, save_dir)
        pd.DataFrame(run_history).to_excel(writer, sheet_name=f'第_{run_id}次运行明细', index=False)
        print(f">>> 第 {run_id} 次实验结束，最佳成本: {best_solution.total_cost:.2f}\n")

    pd.DataFrame(summary_results).to_excel(writer, sheet_name='全部30次宏观数据汇总', index=False)
    writer.close()
    print(f"\n{'=' * 20} End-to-End DRL 对比实验大功告成！ {'=' * 20}")


if __name__ == '__main__':
    run_e2e_drl_experiment()