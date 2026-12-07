import random
import heapq
from max_heap import Patient, MaxHeapPriorityQueue


def run_edge_case_tests():
    print("=== 1. 執行邊界情況測試 (Edge Cases) ===")
    pq = MaxHeapPriorityQueue()

    # 測試 1：空佇列叫號
    assert pq.extract_max() is None, "空佇列應該回傳 None"
    assert pq.is_valid_max_heap()
    print("[PASS] 測試 1：空佇列 extract_max 安全回傳 None")

    # 測試 2：單一病患插入、調升分數與取出
    p1 = Patient("P01", "測試病患", 0, 50.0, 50.0)
    pq.insert(p1)
    assert pq.is_valid_max_heap()
    pq.increase_key("P01", 80.0)
    assert pq.peek_max().effective_score == 80.0
    assert pq.extract_max().patient_id == "P01"
    assert len(pq) == 0
    print("[PASS] 測試 2：單一病患 insert / increase_key / extract_max 正常")

    # 測試 3：所有病患初始分數完全相同（驗證平手時先到先看）
    for i in range(5):
        pq.insert(Patient(f"Same_{i}", f"同分者{i}", arrival_time=i * 2, base_severity=60.0, effective_score=60.0))
    assert pq.is_valid_max_heap()
    extracted_order = [pq.extract_max().patient_id for _ in range(5)]
    assert extracted_order == ["Same_0", "Same_1", "Same_2", "Same_3", "Same_4"]
    print("[PASS] 測試 3：同分病患依抵達時間先後順序正確取出")

    # 測試 4：隨機操作與 Python 內建 heapq 交叉驗證
    random.seed(42)
    ref_heap = []
    for i in range(200):
        sev = random.randint(1, 100)
        pq.insert(Patient(f"R_{i}", f"隨機{i}", i, float(sev), float(sev)))
        heapq.heappush(ref_heap, (-sev, i, f"R_{i}"))
        assert pq.is_valid_max_heap()

    for _ in range(200):
        my_top = pq.extract_max().patient_id
        ref_top = heapq.heappop(ref_heap)[2]
        assert my_top == ref_top, f"不一致: {my_top} != {ref_top}"
    print("[PASS] 測試 4：200 筆隨機資料與 heapq 驗證全數一致\n")


def demo_simulation_trace():
    print("=== 2. 小規模模擬中介過程展示 (n=10) ===")
    random.seed(10)
    patients_data = []
    t = 0
    for i in range(1, 11):
        t += random.randint(0, 2)
        sev = float(random.choice([20, 35, 50, 70, 90]))
        patients_data.append((f"P{i:02d}", f"病患{i}", t, sev))

    pq = MaxHeapPriorityQueue()
    idx = 0
    current_time = 0
    alpha = 1.5
    aging_interval = 4
    service_interval = 3

    while idx < len(patients_data) or len(pq) > 0:
        # 1. 病患抵達 -> INSERT
        while idx < len(patients_data) and patients_data[idx][2] == current_time:
            pid, name, arr_t, sev = patients_data[idx]
            p = Patient(pid, name, arr_t, sev, sev)
            pq.insert(p)
            print(f"[t={current_time:02d}] 抵達 {p} -> INSERT | 目前 Heap 頂端: {pq.peek_max()}")
            idx += 1

        # 2. 定期久候加權 -> INCREASE-KEY
        if current_time > 0 and current_time % aging_interval == 0 and len(pq) > 0:
            for p in list(pq.heap):
                wait = current_time - p.arrival_time
                if wait > 0:
                    new_score = p.base_severity + alpha * wait
                    if new_score > p.effective_score:
                        pq.increase_key(p.patient_id, new_score)
            print(f"[t={current_time:02d}] 久候加權觸發 (α={alpha}) -> 更新後頂端: {pq.peek_max()} | 佇列: {pq.heap}")

        # 3. 診間叫號 -> EXTRACT-MAX
        if current_time > 0 and current_time % service_interval == 0 and len(pq) > 0:
            treated = pq.extract_max()
            wait_time = current_time - treated.arrival_time
            print(f"[t={current_time:02d}] 診間叫號 {treated} (等待 {wait_time} 單位) -> EXTRACT-MAX | 剩餘 {len(pq)} 人")

        current_time += 1


if __name__ == "__main__":
    run_edge_case_tests()
    demo_simulation_trace()
