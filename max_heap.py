from dataclasses import dataclass


@dataclass
class Patient:
    patient_id: str
    name: str
    arrival_time: int
    base_severity: float
    effective_score: float

    def __repr__(self):
        return f"{self.patient_id}(Init:{self.base_severity:.0f}, Eff:{self.effective_score:.1f})"


class MaxHeapPriorityQueue:
    """手寫 Max-Heap 優先佇列（不依賴 heapq），支援 O(lg n) 的 insert、extract_max 與 increase_key"""

    def __init__(self):
        self.heap: list[Patient] = []
        # 雜湊表紀錄 patient_id -> 目前在 heap 陣列中的 index，讓定位只需 O(1)
        self.pos_map: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.heap)

    def _is_higher_priority(self, p1: Patient, p2: Patient) -> bool:
        """比較優先權：有效分數高者優先；同分則較早抵達者優先（Tie-breaking）"""
        if p1.effective_score != p2.effective_score:
            return p1.effective_score > p2.effective_score
        return p1.arrival_time < p2.arrival_time

    def _swap(self, i: int, j: int):
        """交換兩節點並同步更新位置映射表"""
        self.pos_map[self.heap[i].patient_id] = j
        self.pos_map[self.heap[j].patient_id] = i
        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]

    def _sift_up(self, idx: int):
        while idx > 0:
            parent = (idx - 1) // 2
            if self._is_higher_priority(self.heap[idx], self.heap[parent]):
                self._swap(idx, parent)
                idx = parent
            else:
                break

    def _sift_down(self, idx: int):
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

    def insert(self, patient: Patient):
        self.heap.append(patient)
        idx = len(self.heap) - 1
        self.pos_map[patient.patient_id] = idx
        self._sift_up(idx)

    def extract_max(self) -> Patient | None:
        if not self.heap:
            return None
        top = self.heap[0]
        del self.pos_map[top.patient_id]

        last = self.heap.pop()
        if self.heap:
            self.heap[0] = last
            self.pos_map[last.patient_id] = 0
            self._sift_down(0)
        return top

    def increase_key(self, patient_id: str, new_score: float):
        if patient_id not in self.pos_map:
            return
        idx = self.pos_map[patient_id]
        if new_score < self.heap[idx].effective_score:
            raise ValueError("New score must be greater than or equal to current score.")
        self.heap[idx].effective_score = new_score
        self._sift_up(idx)

    def peek_max(self) -> Patient | None:
        return self.heap[0] if self.heap else None

    def is_valid_max_heap(self) -> bool:
        """驗證函式：確認整棵樹符合 Max-Heap 性質與 pos_map 一致性"""
        n = len(self.heap)
        for i in range(n):
            if self.pos_map.get(self.heap[i].patient_id) != i:
                return False
            left, right = 2 * i + 1, 2 * i + 2
            if left < n and self._is_higher_priority(self.heap[left], self.heap[i]):
                return False
            if right < n and self._is_higher_priority(self.heap[right], self.heap[i]):
                return False
        return True
