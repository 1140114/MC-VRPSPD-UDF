"""
对比基准算法 2：混合遗传搜索算法 (Hybrid Genetic Search, HGS)
流派：种群进化与局部搜索结合的 SOTA 代表。
"""
import os
import time
import copy
import random
import pandas as pd

from a import (
    load_problem, generate_initial_solution, calculate_objective_function, plot_best_routes,
    random_removal, greedy_insertion,
    Solution, ProblemDate
)


def hgs_crossover(p1: Solution, p2: Solution, problem: ProblemDate) -> Solution:
    """ 路径级交叉：继承 P1 的部分优质路径，其余节点从 P2 的基因序列中贪婪修补 """
    child = Solution(routes=[], unassigned=[], total_cost=float('inf'))

    # 1. 随机继承 P1 中 50% 的物理路径
    num_routes_to_inherit = max(1, len(p1.routes) // 2)
    inherited_routes = random.sample(p1.routes, num_routes_to_inherit)
    child.routes = copy.deepcopy(inherited_routes)

    # 2. 找出还未被分配的客户
    assigned_ids = set(c.idx for r in child.routes for c in r.customers)
    missing_customers = [c for c in problem.customers if c.idx not in assigned_ids]

    # 3. 将缺失客户放入未分配池，利用局部搜索（贪婪插入）修复子代基因
    child.unassigned = missing_customers
    child = greedy_insertion(child, problem)
    return child


def run_hgs_experiment():
    save_dir = "Experiment_Results"
    os.makedirs(save_dir, exist_ok=True)

    print("正在加载问题数据 (HGS 模式)...")
    problem = load_problem()
    if problem is None: return

    print("正在生成初始解种群...")
    base_sol = generate_initial_solution(problem)
    calculate_objective_function(base_sol, problem)

    num_runs = 30
    max_iter = 500
    pop_size = 10  # 种群规模

    summary_results = []
    excel_path = os.path.join(save_dir, 'HGS_Training_Data.xlsx')
    writer = pd.ExcelWriter(excel_path, engine='openpyxl')

    for run_id in range(1, num_runs + 1):
        print(f"\n{'=' * 20} 开始第 {run_id}/{num_runs} 次独立运行 (HGS) {'=' * 20}")
        run_start_time = time.time()

        # [初始化种群]
        population = []
        for _ in range(pop_size):
            # 通过随机破坏与修复制造种群多样性
            temp_sol = random_removal(base_sol, random.randint(3, 8), problem)
            temp_sol = greedy_insertion(temp_sol, problem)
            population.append(temp_sol)

        population.sort(key=lambda s: s.total_cost)
        best_solution = copy.deepcopy(population[0])
        best_found_iter = 0
        run_history = []

        for i_iter in range(1, max_iter + 1):
            iter_start_time = time.time()

            # [Step 1: 锦标赛选择父母代]
            parents = random.sample(population, 2)
            p1, p2 = min(parents, key=lambda s: s.total_cost), max(parents, key=lambda s: s.total_cost)

            # [Step 2: 基因交叉 Crossover]
            child = hgs_crossover(p1, p2, problem)

            # [Step 3: 基因变异/局部教育 Mutation & Education]
            if random.random() < 0.2:  # 20% 变异率
                child = random_removal(child, random.randint(2, 5), problem)
                child = greedy_insertion(child, problem)

            # [Step 4: 环境选择 (更新种群)]
            population.append(child)
            population.sort(key=lambda s: s.total_cost)
            population.pop()  # 淘汰最差的个体

            current_solution = population[0]
            is_new_best = False

            if current_solution.total_cost < best_solution.total_cost:
                best_solution = copy.deepcopy(current_solution)
                is_new_best = True
                best_found_iter = i_iter

            # [数据采集] 严格对齐
            iter_end_time = time.time()
            _, cost_breakdown, current_fi_time, current_fi_workload = calculate_objective_function(current_solution,
                                                                                                   problem)

            run_history.append({
                '迭代次数': i_iter,
                '当前温度': 0.0,
                '进化操作(HGS)': 'Crossover+LS',
                '获得奖励(模拟)': 100.0 if is_new_best else 0.0,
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
                    f"实验 [{run_id}/{num_runs}] | 迭代 [{i_iter}/{max_iter}] | 种群最优: {current_solution.total_cost:.2f} "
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
    print(f"\n{'=' * 20} HGS 对比实验大功告成！ {'=' * 20}")


if __name__ == '__main__':
    run_hgs_experiment()
