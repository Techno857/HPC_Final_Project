"""Generate report figures from the formal HPC benchmark summary and raw CSVs."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('results/summary.csv'))
    parser.add_argument('--raw', type=Path, default=Path('results/raw.csv'))
    parser.add_argument('--out', type=Path, default=Path('plots'))
    args = parser.parse_args()
    s = pd.read_csv(args.summary)
    raw = pd.read_csv(args.raw)
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.dpi': 140,
                         'savefig.dpi': 300, 'axes.titleweight': 'bold'})
    threads = [1, 2, 4, 8, 16, 28]
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(args.out / (name + '.png'), bbox_inches='tight', facecolor='white')
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for count, group in s.query("algorithm == 'fnv' and backend == 'openmp'").groupby('records'):
        g = group.sort_values('workers')
        ax.plot(g.workers, g.speedup, marker='o', label=f'{count:,} records')
    ax.axhline(1, linestyle='--', color='0.4', label='Sequential baseline')
    ax.set(xlabel='OpenMP threads', ylabel='Speedup (log scale)', title='FNV-1a CPU scalability', xticks=threads, yscale='log')
    ax.grid(axis='y', which='both', alpha=.2); ax.legend()
    save(fig, '01_fnv_openmp')

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for iterations, group in s.query("algorithm == 'pbkdf2' and backend == 'openmp'").groupby('iterations'):
        g = group.sort_values('workers')
        ax.plot(g.workers, g.speedup, marker='o', label=f'{iterations:,} iterations')
    ax.plot(threads, threads, '--', color='0.4', label='Ideal scaling')
    ax.set(xlabel='OpenMP threads', ylabel='Speedup', title='PBKDF2 CPU scalability', xticks=threads, ylim=(0,30))
    ax.grid(axis='y', alpha=.2); ax.legend()
    save(fig, '02_pbkdf2_openmp')

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    counts = sorted(s.query("algorithm == 'fnv'").records.unique())
    x = np.arange(len(counts)); width = .19
    backends = [('sequential','Sequential'), ('openmp','Best OpenMP'), ('cuda_e2e','Best CUDA transfer-inclusive'), ('cuda_kernel','Best CUDA kernel')]
    for j, (backend, label) in enumerate(backends):
        vals = [s.loc[(s.algorithm=='fnv') & (s.backend==backend) & (s.records==count),'speedup'].max() for count in counts]
        ax.bar(x+(j-1.5)*width, vals, width, label=label)
    ax.axhline(1, color='0.4', linestyle='--', linewidth=1)
    ax.set(xticks=x, xticklabels=[f'{c:,}' for c in counts], xlabel='Synthetic records', ylabel='Speedup (log scale)', title='FNV-1a: CPU versus GPU', yscale='log', ylim=(.035,20))
    ax.grid(axis='y', which='both', alpha=.2); ax.legend(fontsize=9, loc='upper left')
    save(fig, '03_fnv_cpu_gpu')

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    g = s.query("algorithm == 'fnv' and records == 1000000 and backend in ['cuda_e2e','cuda_kernel']")
    blocks = sorted(g.workers.unique()); x=np.arange(len(blocks)); width=.32
    for j,(backend,label) in enumerate([('cuda_e2e','Transfer-inclusive'),('cuda_kernel','Kernel-only')]):
        a=g[g.backend==backend].set_index('workers').loc[blocks]
        mid=a.median_seconds.to_numpy()*1000
        error=np.vstack((mid-a.min_seconds.to_numpy()*1000,a.max_seconds.to_numpy()*1000-mid))
        ax.bar(x+(j-.5)*width,mid,width,label=label,yerr=error,capsize=4)
    ax.set(xticks=x,xticklabels=blocks,xlabel='CUDA threads per block',ylabel='Execution time (ms)',title='CUDA timing by block size (1 million records)')
    ax.grid(axis='y',alpha=.2); ax.legend()
    save(fig,'04_cuda_block_timing')

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for workers, label in [(0,'Sequential'),(4,'OpenMP, 4 threads'),(16,'OpenMP, 16 threads'),(28,'OpenMP, 28 threads')]:
        g = s[(s.algorithm=='pbkdf2') & ((s.backend=='sequential') if workers==0 else ((s.backend=='openmp') & (s.workers==workers)))].sort_values('iterations')
        ax.plot(g.iterations,g.median_seconds,marker='o',label=label)
    ax.set(xlabel='PBKDF2 iterations',ylabel='Median execution time (s)',title='PBKDF2 iteration cost (1,000 records)',xscale='log',yscale='log')
    ax.grid(which='both',alpha=.2); ax.legend()
    save(fig,'05_pbkdf2_iteration_cost')

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    labels=[]; values=[]
    for algo, backend, label in [('fnv','sequential','FNV sequential'),('fnv','openmp','FNV OpenMP'),('fnv','cuda_e2e','FNV CUDA e2e'),('fnv','cuda_kernel','FNV CUDA kernel'),('pbkdf2','sequential','PBKDF2 sequential'),('pbkdf2','openmp','PBKDF2 OpenMP')]:
        v=s.loc[(s.algorithm==algo)&(s.backend==backend),'cv_percent'].to_numpy()
        labels.append(label); values.append(v)
    ax.boxplot(values,vert=False,showmeans=False)
    ax.set(yticks=range(1,len(labels)+1),yticklabels=labels,xlabel='Coefficient of variation (%)',title='Timing variability across configurations')
    ax.grid(axis='x',alpha=.2)
    save(fig,'06_variability')
    print(f'Generated six figures from {len(s)} configurations and {len(raw)} raw trials in {args.out}')

if __name__ == '__main__':
    main()
