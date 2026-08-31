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

hellinger = [0.1477, 0.1451, 0.1433, 0.1452, 0.1486, 0.1513, 0.1532, 0.1549,
             0.1562, 0.1574, 0.1596, 0.1614, 0.1630, 0.1642, 0.1653, 0.1662,
             0.1670, 0.1677, 0.1683, 0.1688, 0.1698, 0.1707, 0.1716, 0.1750,
             0.1773, 0.1780, 0.1782]

apmicro = [0.888, 0.887, 0.890, 0.890, 0.891, 0.891, 0.891, 0.890, 0.891,
           0.890, 0.890, 0.890, 0.889, 0.890, 0.889, 0.889, 0.891, 0.891,
           0.890, 0.891, 0.890, 0.889, 0.891, 0.888, 0.889, 0.891, 0.889]

BLUE   = '#2a78d6'
ORANGE = '#eb6834'
GREEN  = '#2ca02c'
SECONDARY_ALPHA = 0.45

fig, ax_left = plt.subplots(figsize=(11, 5))

# Right axis for Chi2
ax_chi2 = ax_left.twinx()

# Second right axis for Hellinger, offset outward
ax_hell = ax_left.twinx()
ax_hell.spines['right'].set_position(('outward', 60))

l1, = ax_left.plot(x_numeric, apmicro, color=BLUE, linewidth=2, marker='o',
                   markersize=4, label='APmicro (overall)')
l2, = ax_chi2.plot(x_numeric, chi2, color=ORANGE, linewidth=2, linestyle='--',
                   marker='s', markersize=4, alpha=SECONDARY_ALPHA,
                   label='Chi² stat')
l3, = ax_hell.plot(x_numeric, hellinger, color=GREEN, linewidth=2, linestyle='--',
                   marker='s', markersize=4, alpha=SECONDARY_ALPHA,
                   label='Hellinger distance')

ax_left.set_xscale('log')
ax_left.set_xlim(0.85, full_x * 1.15)

tick_positions = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, full_x]
tick_labels    = ['1', '2', '4', '8', '16', '32', '64', '128', '256', '384', 'full']
ax_left.set_xticks(tick_positions)
ax_left.set_xticklabels(tick_labels)
ax_left.xaxis.set_minor_locator(ticker.NullLocator())

ax_left.set_ylabel('APmicro (overall)', color=BLUE, fontsize=11)
ax_left.tick_params(axis='y', labelcolor=BLUE)
ax_left.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax_left.set_ylim(0.848, 0.903)

ax_chi2.set_ylabel('Chi² statistic', color=ORANGE, alpha=SECONDARY_ALPHA, fontsize=11)
ax_chi2.tick_params(axis='y', labelcolor=ORANGE)
ax_chi2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f'{v/1000:.0f}k'))

ax_hell.set_ylabel('Hellinger distance', color=GREEN, alpha=SECONDARY_ALPHA, fontsize=11)
ax_hell.tick_params(axis='y', labelcolor=GREEN)
ax_hell.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.3f'))
ax_hell.set_ylim(0.130, 0.210)

ax_left.legend([l1, l2, l3], ['APmicro (overall)', 'Chi² stat', 'Hellinger distance'],
               fontsize=9, loc='upper right', framealpha=0.9)
ax_left.set_xlabel('Max spectra per molecule (training set)', fontsize=11)
ax_left.set_title('Effect of max-k deduplication on classifier performance',
                  fontsize=13, fontweight='medium', pad=10)

plt.tight_layout()
plt.savefig('figures/dedup_sweep_figure.pdf', bbox_inches='tight')
print('Saved.')
