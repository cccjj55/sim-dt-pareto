"""Render the fixed-workload decision chart from a measured accuracy sweep."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
with (root / 'results/accuracy.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
x = [float(r['wall_s']) * 1000 for r in rows]
y = [float(r['rmse_slider_mm']) for r in rows]
navy, teal, red = '#112d40', '#007c77', '#bc4935'
fig, ax = plt.subplots(figsize=(10, 4.25), facecolor='#f5f8fb')
fig.subplots_adjust(left=.09, bottom=.18, right=.965, top=.76)
fig.text(.055, .885, 'Cart–pole   /   Time per rollout vs. position error',
         color=navy, size=18, weight='bold')
fig.text(.056, .805, f"MuJoCo {rows[0]['mujoco']}   •   RK4   •   {rows[0]['duration_s']} s simulated   •   "
         f"{rows[0]['samples']} aligned samples   •   labels show integration step", color='#465f77', size=11)
ax.set_facecolor('#f5f8fb')
ax.set(xlim=(0,max(x)*1.12), ylim=(0,max(max(y)*1.22,1.5)))
ax.axhspan(0,1, color='#def3ed')
ax.axhline(1, color=teal, lw=1.2, ls='--')
ax.text(max(x)*1.08, 1.07, '1 mm budget', color=teal, ha='right', weight='bold')
ax.plot(x,y, lw=2.4, color='#8ea6b8', zorder=2)
for a,b,r in zip(x,y,rows):
    c = red if b > 1 else teal
    ax.scatter(a,b, color=c, edgecolor='white', linewidth=2, s=145, zorder=4)
    ax.annotate(f"{1000*float(r['dt']):g} ms  /  {b:.3f} mm", (a,b),
                xytext=(12 if a < max(x)*.7 else -10, 5 if b>1 else (26 if a < max(x) and a >= max(x)*.7 else 14)), textcoords='offset points',
                ha='left' if a < max(x)*.7 else 'right', size=11, weight='bold', color=c)
ax.set_xlabel(f"Median wall time (ms) over {rows[0]['repeat']} runs", size=11, color=navy)
ax.set_ylabel("Slider RMSE (mm)", size=11, color=navy)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, colors='#486479')
ax.grid(axis='x', alpha=.22)
fig.savefig(root/'docs/accuracy.png', dpi=155)
