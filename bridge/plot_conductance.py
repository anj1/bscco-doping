"""Plot signed imbalances and the fixed-numerator normalization checks."""
if __name__ == '__main__':
    from bridge_limits import cap_memory
    cap_memory()

import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from bridge_output import atomic_file
from response_model import OUT


def table(path):
    with (OUT/path).open() as stream:
        return list(csv.DictReader(stream))


def run():
    data = table('conductance_cas2Jpt_160_250.csv')
    def selected(name):
        return [r for r in data if r['source']==name and float(r['half_window']) in (0., .05)]
    def array(rows, key):
        return np.array([float(r[key]) for r in rows])

    ink, blue, red, gold, grey = '#132f41', '#16726d', '#bb4637', '#965b05', '#536778'
    plt.rcParams.update({'text.color':ink, 'axes.labelcolor':ink, 'xtick.color':grey,
                         'ytick.color':grey, 'font.size':10, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.spines.left':False,
                         'axes.edgecolor':'#cbd4da', 'axes.titleweight':'bold'})
    fig, (a,b) = plt.subplots(1, 2, figsize=(12.4, 5.3))
    fig.subplots_adjust(left=.065, right=.97, top=.73, bottom=.21, wspace=.43)
    fig.text(.05, .91, 'Does the empty spectral weight predict the sign at +350 mV?',
             fontsize=17, weight='bold')
    fig.text(.05, .85, 'Two-orbital calculation   /   Same pair current in every comparison   /   300–400 mV slope window',
             fontsize=11, color=grey)
    a.set_title('A   Changing the normal conductance', loc='left', pad=12)
    cols = [('band_flat', 'A_sum', 'Empty weight', ink, 'o'),
            ('area_to_350', 'A', 'Area to 350 mV', gold, '^'),
            ('band_flat', 'A', 'Flat tip', blue, 'D'),
            ('band_direct', 'A', 'SIS direct limit', red, 's')]
    a.axhline(0, color=grey, lw=.9)
    for name, key, label, color, marker in cols:
        r = selected(name)
        a.plot(array(r,'p'), array(r,key), color=color, marker=marker, ms=5, label=label, lw=1.8)
    a.legend(ncol=2, loc='upper left', frameon=False, fontsize=9, handlelength=1.4,
             columnspacing=1.2, borderaxespad=.1)
    a.set_xticks(array(selected('band_flat'),'p'))
    a.set(xlabel='Mean holes per planar Cu', ylabel='Normalized harmonic A', ylim=(-.065, .191))
    a.grid(axis='y', color='#e7ecef')
    a.set_axisbelow(True)

    b.set_title('B   Which errors matter at p = 0.12?', loc='left', pad=12)
    labels = [('area_to_350','Area to 350 mV'), ('band_flat','Flat tip'),
              ('band_direct','SIS direct limit'), ('archive_both','Archived Cu + O')]
    limit = float(selected('band_flat')[0]['critical'])
    b.axvline(0, color='#dbe3e8', lw=1)
    b.axvline(limit, ymin=.15, ymax=.865, ls='--', color=ink, lw=1.4)
    b.text(limit, 3.49, f' Sign threshold {limit:.2%}', ha='center', fontsize=9, weight='bold')
    for i,(source,label) in enumerate(labels):
        r = selected(source)[0]
        assert float(r['p']) == .12
        v, w = float(r['imbalance']), float(r['error'])
        c = red if v > limit else blue
        y = 3-i
        b.plot([v,w], [y,y], color='#c6d2d9', lw=2.5)
        b.scatter([w], [y], s=62, facecolor='white', edgecolor=grey, lw=1.5, zorder=4)
        b.scatter([v], [y], s=62, color=c, zorder=4)
        b.text(v-.0007 if abs(v-limit)<.004 else v, y-.32, f'{v:.2%}', color=c, ha='center', weight='bold', fontsize=9)
    b.scatter([], [], s=45, color=blue, label='Signed imbalance')
    b.scatter([], [], s=45, facecolor='white', edgecolor=grey, label='Maximum error')
    b.legend(ncol=2, loc='lower left', frameon=False, fontsize=9, columnspacing=1,
             handletextpad=.35)
    b.set_yticks([3,2,1,0], [label for _,label in labels])
    b.set(xlim=(-.009, .053), ylim=(-1.1, 3.96), xlabel='Relative conductance error after common rescaling')
    b.tick_params(axis='y', length=0)
    b.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.text(.05, .045, 'A negative harmonic occurs when the signed imbalance exceeds the threshold. '
             'These are finite-model checks at fixed transmission.', color=grey, fontsize=9.5)
    with atomic_file(OUT/'conductance.png', 'wb') as file:
        fig.savefig(file, format='png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    run()
