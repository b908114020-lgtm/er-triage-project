import random
import gradio as gr
from max_heap import Patient, MaxHeapPriorityQueue


def init_state():
    return {
        "pq": MaxHeapPriorityQueue(),
        "time": 0,
        "counter": 1,
        "logs": [],
        "treated": [],
    }


def render_ui(state):
    pq = state["pq"]
    if not pq.heap:
        tree_str = "（目前候診佇列為空）"
    else:
        lines = []
        for i, p in enumerate(pq.heap):
            depth = (i + 1).bit_length() - 1
            indent = "    " * depth
            role = "👑 Root (下一位)" if i == 0 else f"Node[{i}]"
            lines.append(
                f"{indent}└─ {role}: {p.patient_id} {p.name} | 有效分: {p.effective_score:.1f} (初始:{p.base_severity:.0f}, 抵達:t={p.arrival_time})"
            )
        tree_str = "\n".join(lines)

    array_data = [
        [i, (i - 1) // 2 if i > 0 else "-", p.patient_id, p.name, p.base_severity, round(p.effective_score, 1)]
        for i, p in enumerate(pq.heap)
    ]

    top_info = f"{pq.heap[0].patient_id} ({pq.heap[0].effective_score:.1f}分)" if pq.heap else "無"
    status_md = f"### ⏱️ 系統時間: `t = {state['time']}` ｜ 候診人數: `{len(pq.heap)}` ｜ 下一位優先叫號: `{top_info}`"
    log_str = "\n".join(state["logs"][:12])
    return status_md, tree_str, array_data, log_str, state["treated"]


def add_patient(state, name, severity):
    pid = f"P{state['counter']:02d}"
    state["counter"] += 1
    p_name = name.strip() or f"病患_{pid}"
    p = Patient(pid, p_name, state["time"], float(severity), float(severity))
    state["pq"].insert(p)
    state["logs"].insert(0, f"[t={state['time']:03d}] 🟢 INSERT: {pid} ({p_name}) 抵達，初始嚴重度 {severity}")
    return state, *render_ui(state)


def add_random_patients(state):
    names = ["陳先生", "林小姐", "張阿嬤", "王弟弟", "李先生", "黃小姐"]
    for _ in range(3):
        pid = f"P{state['counter']:02d}"
        state["counter"] += 1
        name = random.choice(names)
        sev = random.choice([20, 35, 50, 65, 85, 95])
        p = Patient(pid, name, state["time"], float(sev), float(sev))
        state["pq"].insert(p)
        state["logs"].insert(0, f"[t={state['time']:03d}] 🟢 INSERT: {pid} ({name}) 抵達，初始嚴重度 {sev}")
    return state, *render_ui(state)


def step_time(state, alpha):
    state["time"] += 1
    updated = 0
    if alpha > 0:
        for p in list(state["pq"].heap):
            wait = state["time"] - p.arrival_time
            new_score = p.base_severity + alpha * wait
            if new_score > p.effective_score:
                state["pq"].increase_key(p.patient_id, new_score)
                updated += 1
    state["logs"].insert(0, f"[t={state['time']:03d}] 🟡 TIME +1 (α={alpha}): 執行 INCREASE-KEY 更新 {updated} 位病患分數")
    return state, *render_ui(state)


def call_next(state):
    top = state["pq"].extract_max()
    if top:
        wait = state["time"] - top.arrival_time
        state["treated"].insert(
            0, [top.patient_id, top.name, top.base_severity, round(top.effective_score, 1), top.arrival_time, state["time"], wait]
        )
        state["logs"].insert(
            0, f"[t={state['time']:03d}] 🔴 EXTRACT-MAX: 叫號 {top.patient_id} ({top.name})，有效分 {top.effective_score:.1f}，等待 {wait} 單位"
        )
    else:
        state["logs"].insert(0, f"[t={state['time']:03d}] ⚠️ 佇列為空，無病患可叫號")
    return state, *render_ui(state)


def reset_all():
    s = init_state()
    return s, *render_ui(s)


with gr.Blocks(title="急診檢傷優先順序調度系統", theme=gr.themes.Soft()) as demo:
    state = gr.State(init_state())

    gr.Markdown("# 🏥 急診檢傷優先順序調度系統 (Max-Heap Priority Queue)")
    status_display = gr.Markdown("### ⏱️ 系統時間: `t = 0` ｜ 候診人數: `0` ｜ 下一位優先叫號: `無`")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### ➕ 1. 新病患掛號 (INSERT)")
            name_in = gr.Textbox(label="病患姓名", placeholder="例如：王小明")
            sev_in = gr.Slider(10, 100, value=50, step=5, label="初始嚴重度 (10~100)")
            btn_add = gr.Button("掛號加入佇列 (INSERT)", variant="primary")
            btn_rand = gr.Button("隨機生成 3 位病患")

            gr.Markdown("### ⏱️ 2. 時間推進與動態加權")
            alpha_in = gr.Slider(0.0, 5.0, value=1.5, step=0.5, label="久候加權係數 α")
            btn_time = gr.Button("時間 +1 單位 (觸發 INCREASE-KEY)")

            gr.Markdown("### 🩺 3. 診間叫號看診")
            btn_call = gr.Button("叫號下一位 (EXTRACT-MAX)", variant="stop")
            btn_reset = gr.Button("🔄 重置系統")

        with gr.Column(scale=2):
            gr.Markdown("### 🌳 Max-Heap 樹狀結構即時狀態")
            tree_out = gr.Code(label="二元樹層級視覺化", language=None, lines=9)

            gr.Markdown("### 📋 底層 0-based 陣列儲存狀態")
            array_out = gr.Dataframe(
                headers=["Index", "Parent", "ID", "姓名", "初始分", "有效分 (Key)"],
                interactive=False,
            )

    with gr.Row():
        with gr.Column():
            gr.Markdown("### 📜 演算法操作日誌 (Trace Log)")
            log_out = gr.Code(label="即時執行紀錄", language=None, lines=8)
        with gr.Column():
            gr.Markdown("### ✅ 已看診病患統計")
            treated_out = gr.Dataframe(
                headers=["ID", "姓名", "初始分", "看診時分數", "抵達時間", "看診時間", "總等待時間"],
                interactive=False,
            )

    outputs = [state, status_display, tree_out, array_out, log_out, treated_out]
    btn_add.click(add_patient, [state, name_in, sev_in], outputs)
    btn_rand.click(add_random_patients, [state], outputs)
    btn_time.click(step_time, [state, alpha_in], outputs)
    btn_call.click(call_next, [state], outputs)
    btn_reset.click(reset_all, [], outputs)

if __name__ == "__main__":
    demo.launch(share=True)
