import random
import time
import matplotlib.pyplot as plt
from max_heap import Patient, MaxHeapPriorityQueue


# ==========================================
# 暴力對照組：未排序陣列 (Naive List)
# INSERT O(1), EXTRACT-MAX O(n), INCREASE-KEY O(n)
# ==========================================
class NaiveListPriorityQueue:
    def __init__(self):
        self.items: list[Patient] = []

    def __len__(self) -> int:
        return len(self.items)

    def insert(self, patient: Patient):
        self.items.append(patient)

    def extract_max(self) -> Patient | None:
        if not self.items:
            return None
        best_idx = 0
        for i in range(1, len(self.items)):
            p1, p2 = self.items[i], self.items[best_idx]
            if (p1.effective_score > p2.effective_score) or (
                p1.effective_score == p2.effective_score and p1.arrival_time < p2.arrival_time
            ):
                best_idx = i
        return self.items.pop(best_idx)

    def increase_key(self, patient_id: str, new_score: float):
        for p in self.items:
            if p.patient_id == patient_id:
                p.effective_score = new_score
                break


def generate_synthetic_data(n: int, seed: int = 42) -> list[tuple[str, str, int, float]]:
    random.seed(seed)
    data = []
    current_t = 0
    for i in range(n):
        current_t += random.randint(0, 2)
        severity = float(min(100, max(1, int(random.triangular(10, 100, 35)))))
        data.append((f"P{i:05d}", f"病患{i}", current_t, severity))
    return data


def simulate(pq_class, patients_data, alpha: float = 0.5, aging_interval: int = 10, service_interval: int = 2) -> dict:
    pq = pq_class()
    arrival_idx = 0
    total = len(patients_data)
    current_time = 0
    wait_times = []
    max_wait_low_sev = 0

    while arrival_idx < total or len(pq) > 0:
        while arrival_idx < total and patients_data[arrival_idx][2] == current_time:
            pid, name, arr_t, sev = patients_data[arrival_idx]
            pq.insert(Patient(pid, name, arr_t, sev, sev))
            arrival_idx += 1

        if alpha > 0 and current_time > 0 and current_time % aging_interval == 0 and len(pq) > 0:
            current_list = list(pq.heap) if hasattr(pq, "heap") else list(pq.items)
            for p in current_list:
                wait = current_time - p.arrival_time
                if wait > 0:
                    new_score = p.base_severity + alpha * wait
                    if new_score > p.effective_score:
                        pq.increase_key(p.patient_id, new_score)

        if current_time > 0 and current_time % service_interval == 0 and len(pq) > 0:
            treated = pq.extract_max()
            wait_time = current_time - treated.arrival_time
            wait_times.append(wait_time)
            if treated.base_severity <= 30:
                max_wait_low_sev = max(max_wait_low_sev, wait_time)

        current_time += 1

    return {
        "avg_wait": sum(wait_times) / len(wait_times) if wait_times else 0,
        "max_wait_all": max(wait_times) if wait_times else 0,
        "max_wait_low_sev": max_wait_low_sev,
    }


def run_benchmarks():
    sizes = [100, 500, 1000, 2500, 5000, 8000]
    heap_times = []
    naive_times = []

    print("=== 1. 演算法執行時間實測 (Max-Heap vs Naive List) ===")
    print(f"{'規模 (n)':<10} | {'Max-Heap (秒)':<15} | {'Naive List (秒)':<15} | {'加速倍數':<10}")
    print("-" * 58)

    for n in sizes:
        data = generate_synthetic_data(n)

        t0 = time.perf_counter()
        simulate(MaxHeapPriorityQueue, data)
        t_heap = time.perf_counter() - t0
        heap_times.append(t_heap)

        t0 = time.perf_counter()
        simulate(NaiveListPriorityQueue, data)
        t_naive = time.perf_counter() - t0
        naive_times.append(t_naive)

        speedup = t_naive / t_heap if t_heap > 0 else 0
        print(f"{n:<10} | {t_heap:<15.5f} | {t_naive:<15.5f} | {speedup:.1f}x")

    # 繪製複雜度對比折線圖
    plt.figure(figsize=(8, 5))
    plt.plot(sizes, heap_times, marker="o", linewidth=2, label="Max-Heap PQ - O(n log n)")
    plt.plot(sizes, naive_times, marker="s", linewidth=2, linestyle="--", label="Naive Unsorted List - O(n^2)")
    plt.title("ER Triage Simulation: Runtime Comparison by Input Size")
    plt.xlabel("Number of Patients (n)")
    plt.ylabel("Execution Time (seconds)")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()
    plt.savefig("complexity_chart.png", dpi=300)
    print("\n[已儲存圖表] complexity_chart.png")

    print("\n=== 2. 臨床調度策略比較 (n=2000) ===")
    test_data = generate_synthetic_data(2000, seed=99)
    res_pure = simulate(MaxHeapPriorityQueue, test_data, alpha=0.0)
    res_aging = simulate(MaxHeapPriorityQueue, test_data, alpha=0.5)

    print(f"策略 A - 純嚴重度 (alpha=0.0): 平均等待 = {res_pure['avg_wait']:.2f}, 輕症最長等待 = {res_pure['max_wait_low_sev']}")
    print(f"策略 B - 動態加權 (alpha=0.5): 平均等待 = {res_aging['avg_wait']:.2f}, 輕症最長等待 = {res_aging['max_wait_low_sev']}")


if __name__ == "__main__":
    run_benchmarks()
