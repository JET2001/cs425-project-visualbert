import pandas as pd
import re
from pathlib import Path

# Path to your uploaded log

LOG_PATH = "./final_logs/phaseA6-attn-supervision1762719270422.0.log"
OUT_PATH = "./processed/supervised-attn.xlsx"

log_path = Path(LOG_PATH)
pattern = r"Step (\d+).*?F1 \[Eval\]\s([\d\.]+).*?Loss\s([\d\.]+).*?Train Loss\s([\d\.]+)"
# Robust regex to capture: Step <num> ... F1 [Eval] <float>
step_eval_pattern = re.compile(
    r"Step (\d+).*?F1 \[Eval\]\s([\d\.]+).*?Loss\s([\d\.]+).*?Train Loss\s([\d\.]+)",
    re.IGNORECASE
)
misc_eval_pattern = re.compile(
    r"Step\s+(\d+).*?F1\s([\d\.]+).*?Threshold\s([\d\.]+).*?Precision\s([\d\.]+).*?Recall\s([\d\.]+)",
    re.IGNORECASE
)
records = []

with log_path.open("r", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = step_eval_pattern.search(line)
        if m:
            step = int(m.group(1))
            f1_eval = float(m.group(2))
            loss = float(m.group(3))
            train_loss = float(m.group(4))
            records.append((step, f1_eval, loss, train_loss))

# with log_path.open("r", encoding="utf-8", errors="ignore") as f:
#     for line in f:
#         m = misc_eval_pattern.search(line)
#         if m:
#             step = int(m.group(1))
#             f1 = float(m.group(2))
#             threshold = float(m.group(3))
#             precision = float(m.group(4))
#             recall = float(m.group(5))
#             records.append((step, f1, threshold, precision, recall))
# steps = []
# f1_eval = []
# Create DataFrame
df = pd.DataFrame(records, columns=["step", "F1 [Eval]", "Loss", "Train Loss"])
# df = pd.DataFrame(records, columns = ['step', 'F1', 'Threshold', 'Precision', 'Recall'])

# Convert to numeric just in case (optional)
df = df.apply(pd.to_numeric)

# Sort by step (useful if log order is not guaranteed)
df = df.sort_values("step").reset_index(drop=True)

# with log_path.open("r", encoding="utf-8", errors="ignore") as f:
#     for line in f:
#         m = step_eval_pattern.search(line)
#         if m:
#             steps.append(int(m.group(1)))
#             f1_eval.append(float(m.group(2)))
#             train
# # Build DataFrame
# df = pd.DataFrame({"step": steps, "F1@0.25": f1_eval}).sort_values("step").reset_index(drop=True)

# # (Optional) drop duplicate steps keeping the last occurrence in the log
# df = df.drop_duplicates(subset=["step"], keep="last").reset_index(drop=True)

# Save to CSV and show
df.to_excel(OUT_PATH, index=False)


