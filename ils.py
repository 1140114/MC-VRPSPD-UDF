"""
对比基准算法 1：迭代局部搜索算法 (Iterated Local Search, ILS)
流派：单轨小邻域/扰动搜索流派的代表。
"""
import os
import time
import copy
import random
import math
import pandas as pd

from a import (
    load_problem, generate_initial_solution, calculate_objective_function, plot_best_routes,
    random_removal, worst_removal, greedy_insertion,
    Solution, ProblemDate
)


def run_ils_experiment():
    save_dir = "Experiment_Results"
    os.makedirs(save_dir, exist_ok=True)

    print("正在加载问题数据 (ILS 模式)...")
    problem = load_problem()
    if problem is None: return

    print("正在生成初始解...")
    base_initial_solution = generate_initial_solution(problem)
    total_cost, cost_breakdown, fi_time, fi_workload = calculate_objective_function(base_initial_solution, problem)
    base_initial_solution.total_cost = total_cost

    print("\n--- 初始解评估报告 ---")
    print(f"系统初始总成本 (包含公平性惩罚): ￥{total_cost:.2f}\n")

    num_runs = 30
    max_iter = 500

    summary_results = []
    excel_path = os.path.join(save_dir, 'ILS_Training_Data.xlsx')
    writer = pd.ExcelWriter(excel_path, engine='openpyxl')

    for run_id in range(1, num_runs + 1):
        print(f"\n{'=' * 20} 开始第 {run_id}/{num_runs} 次独立运行 (ILS) {'=' * 20}")
        run_start_time = time.time()

        current_solution = copy.deepcopy(base_initial_solution)
        best_solution = copy.deepcopy(base_initial_solution)

        best_found_iter = 0
        run_history = []

        for i_iter in range(1, max_iter + 1):
            iter_start_time = time.time()

            # [Step 1: 扰动 Perturbation] 随机拔除 20%~40% 的节点以跳出局部最优
            q_perturb = random.randint(max(2, int(len(problem.customers) * 0.2)),
                                       max(4, int(len(problem.customers) * 0.4)))
            perturbed_sol = random_removal(current_solution, q_perturb, problem)
            candidate_sol = greedy_insertion(perturbed_sol, problem)

            # [Step 2: 局部搜索 Local Search] 针对扰动后的解，进行深度的微调 (移除 1-2 个最差节点并重新插入)
            # ILS 核心：循环局部搜索直到无法改善
            ls_improved = True
            while ls_improved:
                ls_improved = False
                ls_temp_sol = worst_removal(candidate_sol, 2, problem)  # 拔掉 2 个成本贡献最大的节点
                ls_temp_sol = greedy_insertion(ls_temp_sol, problem)
                if ls_temp_sol.total_cost < candidate_sol.total_cost:
                    candidate_sol = ls_temp_sol
                    ls_improved = True

            # [Step 3: 接受准则 Acceptance Criterion]
            is_new_best = False
            action_type = "Perturb+LS"
            reward_sim = 0.0

            if candidate_sol.total_cost < best_solution.total_cost:
                current_solution = candidate_sol
                best_solution = candidate_sol
                is_new_best = True
                best_found_iter = i_iter
                reward_sim = 100.0
            elif candidate_sol.total_cost < current_solution.total_cost:
                current_solution = candidate_sol
                reward_sim = 50.0
            else:
                # ILS 偶尔也接受劣解以保持多样性 (类似退火)
                if random.random() < 0.05:
                    current_solution = candidate_sol
                    reward_sim = 10.0
                else:
                    reward_sim = 0.0

            # [数据采集] 严格对齐
            iter_end_time = time.time()
            _, cost_breakdown, current_fi_time, current_fi_workload = calculate_objective_function(current_solution,
                                                                                                   problem)

            run_history.append({
                '迭代次数': i_iter,
                '当前温度': 0.0,  # ILS无温度
                '动作类型(ILS)': action_type,
                '获得奖励(模拟)': reward_sim,
                '是否破纪录': is_new_best,
                '当前解总成本': current_solution.total_cost,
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
                print(
                    f"实验 [{run_id}/{num_runs}] | 迭代 [{i_iter}/{max_iter}] | 成本: {current_solution.total_cost:.2f} "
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
    print(f"\n{'=' * 20} ILS 对比实验大功告成！ {'=' * 20}")


if __name__ == '__main__':
    run_ils_experiment()