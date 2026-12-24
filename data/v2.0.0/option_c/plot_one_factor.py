import csv
from pathlib import Path
import sys
import matplotlib.pyplot as plt

input_path, output_path = map(Path, sys.argv[1:])
with input_path.open(encoding='utf-8', newline='') as stream:
    contrasts = list(csv.DictReader(stream))

fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.45), sharey=True, layout='constrained')
factors = [('support', '20 to 100 positives'), ('coverage', '50% to 100% coverage'),
           ('delay', 'Two months to immediate')]
for axis, column, title in zip(axes, ['detection_change_pp', 'false_alarm_change_pp'],
                               ['Five-point decline', 'No decline']):
    axis.axvline(0, color='#888888', linewidth=.8)
    for row, (factor, label) in enumerate(factors):
        for monitor, offset, marker, color in [
            ('monthly',-.15,'o','#136c92'), ('ewma',.15,'s','#ad431f')
        ]:
            values = [float(item[column]) for item in contrasts
                      if item['factor'] == factor and item['monitor'] == monitor]
            axis.hlines(row+offset, min(values), max(values), color=color, alpha=.45)
            axis.scatter(values, [row+offset]*len(values), marker=marker, color=color,
                         s=15, label=monitor.title() if row==0 else None)
    axis.set_title(title, fontsize=10)
    axis.set_xlabel('Change in alarm probability (percentage points)', fontsize=8)
    axis.tick_params(labelsize=8)
    axis.set_yticks(range(len(factors)), [label for _,label in factors])
    axis.grid(axis='x', alpha=.22)
axes[0].invert_yaxis()
axes[1].legend(fontsize=8)
fig.savefig(output_path, metadata={'CreationDate':None})
