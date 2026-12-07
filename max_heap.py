from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class Patient:
    patient_id: str
    name: str
    arrival_time: int
    base_score: float
    effective_score: float

    def __repr__(self) -> str:
        return (
            f"{self.patient_id}({self.name}, "
            f"eff={self.effective_score:.1f}/base={self.base_score:.0f}, t={self.arrival_time})"
        )


class ERPriorityQueue:
    """0-indexed Max-Heap + pos_map 雜湊表索引，支援 O(lg n) 動態增分"""

    def __init__(self, trace: bool = False):
        self.heap: List[Patient] = []
        self.pos_map: Dict[str, int] = {}
        self.trace = trace

    def __len__(self) -> int:
        return len(self.heap)

    def _log(self, msg: str) -> None:
        if self.trace:
            print(f"    [Heap Trace] {msg}")

    def _is_higher_priority(self, p1: Patient, p2: Patient) -> bool:
        if p1.effective_score != p2.effective_score:
            return p1.effective_score > p2.effective_score
        return p1.arrival_time < p2.arrival_time

    def _swap(self, i: int, j: int) -> None:
        self._log(
            f"swap index {i} ({self.heap[i].patient_id}:{self.heap[i].effective_score:.1f}) "
            f"<-> {j} ({self.heap[j].patient_id}:{self.heap[j].effective_score:.1f})"
        )
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]
        self.pos_map[self.heap[i].patient_id] = i
        self.pos_map[self.heap[j].patient_id] = j

    def _sift_up(self, idx: int) -> None:
        while idx > 0:
            parent = (idx - 1) // 2
            if self._is_higher_priority(self.heap[idx], self.heap[parent]):
                self._swap(idx, parent)
                idx = parent
            else:
                break

    def _sift_down(self, idx: int) -> None:
        n = len(self.heap)
        while True:
            largest = idx
            left = 2 * idx + 1
            right = 2 * idx + 2

            if left < n and self._is_higher_priority(self.heap[left], self.heap[largest]):
                largest = left
            if right < n and self._is_higher_priority(self.heap[right], self.heap[largest]):
                largest = right

            if largest != idx:
                self._swap(idx, largest)
                idx = largest
            else:
                break

    def peek_max(self) -> Optional[Patient]:
        return self.heap[0] if self.heap else None

    def insert(self, patient: Patient) -> None:
        if patient.patient_id in self.pos_map:
            raise ValueError(f"病患 ID 重複: {patient.patient_id}")
        idx = len(self.heap)
        self.heap.append(patient)
        self.pos_map[patient.patient_id] = idx
        self._log(f"INSERT {patient} at index {idx}")
        self._sift_up(idx)

    def extract_max(self) -> Optional[Patient]:
        if not self.heap:
            self._log("EXTRACT-MAX: 佇列為空，安全回傳 None")
            return None

        top = self.heap[0]
        last = self.heap.pop()
        del self.pos_map[top.patient_id]

        if self.heap:
            self.heap[0] = last
            self.pos_map[last.patient_id] = 0
            self._log(f"EXTRACT-MAX 取出 {top}，將尾端 {last.patient_id} 移至 root 並 sift_down")
            self._sift_down(0)
        else:
            self._log(f"EXTRACT-MAX 取出最後一位病患 {top}")

        return top

    def increase_key(self, patient_id: str, new_score: float) -> bool:
        if patient_id not in self.pos_map:
            return False
        idx = self.pos_map[patient_id]
        old_score = self.heap[idx].effective_score
        if new_score <= old_score:
            return False

        self.heap[idx].effective_score = new_score
        self._log(f"INCREASE-KEY {patient_id}: {old_score:.1f} -> {new_score:.1f} (at index {idx})")
        self._sift_up(idx)
        return True

    def is_max_heap(self) -> bool:
        n = len(self.heap)
        if len(self.pos_map) != n:
            return False
        for i in range(n):
            if self.pos_map.get(self.heap[i].patient_id) != i:
                return False
            left, right = 2 * i + 1, 2 * i + 2
            if left < n and self._is_higher_priority(self.heap[left], self.heap[i]):
                return False
            if right < n and self._is_higher_priority(self.heap[right], self.heap[i]):
                return False
        return True


class NaiveListPriorityQueue:
    """暴力法對照組：未排序 list，每次 extract_max 需線性掃描 O(n)"""

    def __init__(self):
        self.items: List[Patient] = []

    def insert(self, patient: Patient) -> None:
        self.items.append(patient)

    def extract_max(self) -> Optional[Patient]:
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


class ERSimulator:
    """急診室離散時間模擬器（含看診耗時 consult_duration 與久候加權）"""

    def __init__(
        self,
        consult_duration: int = 3,
        aging_interval: int = 4,
        wait_weight: float = 1.5,
        trace: bool = False,
    ):
        self.consult_duration = consult_duration
        self.aging_interval = aging_interval
        self.wait_weight = wait_weight
        self.trace = trace

    def run(self, arrivals: List[Patient]) -> Dict:
        pq = ERPriorityQueue(trace=self.trace)
        queue_arrivals = [
            Patient(p.patient_id, p.name, p.arrival_time, p.base_score, p.base_score)
            for p in arrivals
        ]
        queue_arrivals.sort(key=lambda x: x.arrival_time)

        idx = 0
        n = len(queue_arrivals)
        current_time = 0
        next_free_time = 0
        treated_records = []

        while idx < n or len(pq) > 0:
            while idx < n and queue_arrivals[idx].arrival_time == current_time:
                p = queue_arrivals[idx]
                if self.trace:
                    print(f"[t={current_time:03d}] 🟢 抵達: {p}")
                pq.insert(p)
                idx += 1

            if (
                self.wait_weight > 0
                and current_time > 0
                and current_time % self.aging_interval == 0
                and len(pq) > 0
            ):
                if self.trace:
                    print(f"[t={current_time:03d}] 🟡 久候加權觸發 (α={self.wait_weight})")
                for p in list(pq.heap):
                    wait = current_time - p.arrival_time
                    if wait > 0:
                        new_score = p.base_score + self.wait_weight * wait
                        pq.increase_key(p.patient_id, new_score)

            if current_time >= next_free_time and len(pq) > 0:
                patient = pq.extract_max()
                wait_time = current_time - patient.arrival_time
                next_free_time = current_time + self.consult_duration
                treated_records.append(
                    {
                        "patient_id": patient.patient_id,
                        "base_score": patient.base_score,
                        "final_score": patient.effective_score,
                        "wait_time": wait_time,
                    }
                )
                if self.trace:
                    print(
                        f"[t={current_time:03d}] 🔴 叫號看診: {patient.patient_id} "
                        f"(初始:{patient.base_score:.0f} -> 有效:{patient.effective_score:.1f}, "
                        f"等待:{wait_time}分, 剩餘:{len(pq)}人)"
                    )

            current_time += 1

        all_waits = [r["wait_time"] for r in treated_records]
        low_sev_waits = [r["wait_time"] for r in treated_records if r["base_score"] <= 35]

        return {
            "avg_wait": sum(all_waits) / len(all_waits) if all_waits else 0,
            "max_wait_all": max(all_waits) if all_waits else 0,
            "max_wait_low_severity": max(low_sev_waits) if low_sev_waits else 0,
            "avg_wait_low_severity": sum(low_sev_waits) / len(low_sev_waits) if low_sev_waits else 0,
        }
