import random
import heapq
import math
from typing import Dict
from max_heap import Patient, ERPriorityQueue, ERSimulator


def run_verification_suite():
    print("=== 1. 執行邊界情況測試與 heapq 混合操作驗證 ===")
    pq = ERPriorityQueue()

    # Edge Case 1: 空佇列
    assert pq.extract_max() is None
    assert pq.is_max_heap()

    # Edge Case 2: 單一元素與增分
    pq.insert(Patient("P01", "測試者", 0, 40.0, 40.0))
    pq.increase_key("P01", 85.0)
    assert pq.peek_max().effective_score == 85.0
    assert pq.extract_max().patient_id == "P01"

    # Edge Case 3: 同分 FIFO 順序
    for i in range(5):
        pq.insert(Patient(f"S{i}", f"同分{i}", arrival_time=i, base_score=50.0, effective_score=50.0))
    assert [pq.extract_max().patient_id for _ in range(5)] == ["S0", "S1", "S2", "S3", "S4"]

    # 500 次隨機混合操作 (Insert + Increase-Key + Extract-Max) 對照 Python heapq
    random.seed(42)
    pq = ERPriorityQueue()
    ref_heap = []
    latest_score: Dict[str, float] = {}
    arrival_map: Dict[str, int] = {}

    for step in range(500):
        op = random.choice(["insert", "insert", "increase", "extract"])
        if op == "insert" or not latest_score:
            pid = f"R{step}"
            sev = float(random.randint(1, 100))
            pq.insert(Patient(pid, pid, step, sev, sev))
            latest_score[pid] = sev
            arrival_map[pid] = step
            heapq.heappush(ref_heap, (-sev, step, pid))
        elif op == "increase":
            pid = random.choice(list(latest_score.keys()))
            new_sev = latest_score[pid] + random.randint(1, 30)
            pq.increase_key(pid, new_sev)
            latest_score[pid] = new_sev
            heapq.heappush(ref_heap, (-new_sev, arrival_map[pid], pid))
        elif op == "extract":
            got = pq.extract_max()
            while ref_heap:
                neg_s, arr, pid = heapq.heappop(ref_heap)
                if pid in latest_score and math.isclose(-neg_s, latest_score[pid]):
                    del latest_score[pid]
                    assert got.patient_id == pid
                    break
        assert pq.is_max_heap(), f"Step {step} 破壞了 Max-Heap 性質！"

    print("[PASS] 所有邊界測試與 500 次隨機混合操作驗證全數通過！\n")


def demo_trace():
    print("=== 2. 小規模模擬中介過程追蹤 (n=8, 含內部索引交換路徑) ===")
    random.seed(7)
    names = ["陳先生", "林小姐", "張阿嬤", "王弟弟", "李先生", "黃小姐", "吳伯伯", "周同學"]
    mini_data = []
    t = 0
    for i in range(1, 9):
        t += random.randint(0, 2)
        sev = float(random.choice([20, 35, 50, 75, 90]))
        mini_data.append(Patient(f"P{i:02d}", names[i - 1], t, sev, sev))

    demo_sim = ERSimulator(consult_duration=2, aging_interval=3, wait_weight=2.0, trace=True)
    demo_sim.run(mini_data)


if __name__ == "__main__":
    run_verification_suite()
    demo_trace()
