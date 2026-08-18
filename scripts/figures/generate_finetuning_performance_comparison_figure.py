import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

max_k_vals = [1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40,
              44, 48, 52, 56, 64, 72, 80, 128, 256, 384]
full_x = 384 * 1.6
x_numeric = [float(k) for k in max_k_vals] + [full_x]

chi2 = [127978.0, 123244.4, 123182.7, 119520.0, 112969.6, 109245.3, 107405.8,
        105650.3, 104016.5, 102761.6, 101049.8, 100969.9, 101574.3, 102207.1,
        102839.3, 103311.8, 103747.0, 104188.1, 104734.4, 105293.9, 106126.9,
        106899.4, 107756.3, 111021.2, 114559.1, 115338.8, 115543.3]

apmicro = [0.889, 0.890, 0.892, 0.894, 0.894, 0.894, 0.894, 0.894, 0.894,
           0.895, 0.894, 0.894, 0.893, 0.894, 0.894, 0.894, 0.894, 0.893,
           0.894, 0.894, 0.893, 0.893, 0.893, 0.893, 0.894, 0.892, 0.884]

BLUE   = '#2a78d6'
ORANGE = '#eb6834'

fig, ax1 = plt.subplots(figsize=(11, 5))
ax1_r = ax1.twinx()

l1, = ax1.plot(x_numeric, apmicro, color=BLUE, linewidth=2, marker='o',
               markersize=4, label='APmicro (overall)')
l2, = ax1_r.plot(x_numeric, chi2, color=ORANGE, linewidth=2, linestyle='--',
                 marker='s', markersize=4, label='Chi² stat')

ax1.axhline(0.852, color=BLUE, linewidth=1, linestyle=':', alpha=0.5)
ax1.axhline(0.867, color=BLUE, linewidth=1, linestyle=':', alpha=0.5)
ax1.text(1.0, 0.8525, 'CANOPUS only', fontsize=8, color=BLUE, alpha=0.7, va='bottom')
ax1.text(1.0, 0.8675, 'MSGym Computed FP', fontsize=8, color=BLUE, alpha=0.7, va='bottom')

ax1.set_xscale('log')
ax1.set_xlim(0.85, full_x * 1.15)
tick_positions = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, full_x]
tick_labels    = ['1', '2', '4', '8', '16', '32', '64', '128', '256', '384', 'full']
ax1.set_xticks(tick_positions)
ax1.set_xticklabels(tick_labels)
ax1.xaxis.set_minor_locator(ticker.NullLocator())

ax1.set_ylabel('APmicro (overall)', color=BLUE, fontsize=11)
ax1.tick_params(axis='y', labelcolor=BLUE)
ax1.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax1.set_ylim(0.848, 0.903)

ax1_r.set_ylabel('Chi² statistic', color=ORANGE, fontsize=11)
ax1_r.tick_params(axis='y', labelcolor=ORANGE)
ax1_r.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))

ax1.legend([l1, l2], ['APmicro (overall)', 'Chi² stat'],
           fontsize=9, loc='upper right', framealpha=0.9)
ax1.set_xlabel('Max spectra per molecule (training set)', fontsize=11)
ax1.set_title('Effect of max-k deduplication on classifier performance',
              fontsize=13, fontweight='medium', pad=10)

plt.savefig('figures/dedup_sweep_figure.pdf', bbox_inches='tight')
print('Saved.')
