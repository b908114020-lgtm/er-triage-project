import random
import time
from typing import List
import matplotlib.pyplot as plt
from max_heap import Patient, ERPriorityQueue, NaiveListPriorityQueue, ERSimulator


def generate_patients(n: int, seed: int = 2026) -> List[Patient]:
    random.seed(seed)
    names = ["陳先生", "林小姐", "張阿嬤", "王弟弟", "李先生", "黃小姐", "吳伯伯", "周同學"]
    patients = []
    t = 0
    for i in range(1, n + 1):
        t += random.randint(0, 2)
        sev = round(random.triangular(10, 100, 35), 0)
        patients.append(Patient(f"P{i:04d}", random.choice(names), t, sev, sev))
    return patients


def run_clinical_strategy_comparison():
    print("=== 1. 臨床策略對照實驗 (n=500 病患)：純嚴重度 vs. 動態加權 ===")
    dataset = generate_patients(500, seed=99)

    sim_no_aging = ERSimulator(consult_duration=2, aging_interval=5, wait_weight=0.0, trace=False)
    res_a = sim_no_aging.run(dataset)

    sim_with_aging = ERSimulator(consult_duration=2, aging_interval=5, wait_weight=1.5, trace=False)
    res_b = sim_with_aging.run(dataset)

    print(f"{'策略指標':<26} | {'策略 A (純嚴重度 α=0)':<20} | {'策略 B (動態加權 α=1.5)':<20}")
    print("-" * 74)
    print(f"{'全體平均等待時間 (分)':<24} | {res_a['avg_wait']:<22.2f} | {res_b['avg_wait']:<22.2f}")
    print(f"{'全體最長等待時間 (分)':<24} | {res_a['max_wait_all']:<22} | {res_b['max_wait_all']:<22}")
    print(f"{'輕症(<=35)平均等待 (分)':<24} | {res_a['avg_wait_low_severity']:<22.2f} | {res_b['avg_wait_low_severity']:<22.2f}")
    print(f"{'輕症(<=35)最長等待 (分)':<24} | {res_a['max_wait_low_severity']:<22} | {res_b['max_wait_low_severity']:<22}\n")


def run_complexity_benchmark():
    print("=== 2. 演算法時間複雜度實測 (Max-Heap vs. 暴力法 List) ===")
    sizes = [200, 500, 1000, 2000, 4000, 6000]
    heap_times = []
    naive_times = []

    for n in sizes:
        data = generate_patients(n, seed=n)

        t0 = time.perf_counter()
        pq = ERPriorityQueue()
        for p in data:
            pq.insert(Patient(p.patient_id, p.name, p.arrival_time, p.base_score, p.base_score))
        for i in range(0, n, 2):
            pq.increase_key(data[i].patient_id, data[i].base_score + 25.0)
        while len(pq) > 0:
            pq.extract_max()
        heap_times.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        naive = NaiveListPriorityQueue()
        for p in data:
            naive.insert(Patient(p.patient_id, p.name, p.arrival_time, p.base_score, p.base_score))
        while naive.items:
            naive.extract_max()
        naive_times.append((time.perf_counter() - t0) * 1000)

        print(f"n = {n:5d} | Max-Heap: {heap_times[-1]:7.2f} ms | Naive List: {naive_times[-1]:8.2f} ms")

    plt.figure(figsize=(8, 5))
    plt.plot(sizes, heap_times, "o-", linewidth=2, color="#1f77b4", label="Hand-crafted Max-Heap O(n lg n)")
    plt.plot(sizes, naive_times, "s--", linewidth=2, color="#d62728", label="Unsorted List (Brute Force) O(n^2)")
    plt.title("ER Triage Priority Queue Performance: Max-Heap vs. Unsorted List")
    plt.xlabel("Number of Patients (n)")
    plt.ylabel("Total Execution Time (ms)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("complexity_comparison.png", dpi=150)
    print("\n[圖表已儲存] complexity_comparison.png")


if __name__ == "__main__":
    run_clinical_strategy_comparison()
    run_complexity_benchmark()
