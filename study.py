"""One-step extrapolation on published scaling curves."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import nnls


def forecast(counts, totals, target):
    """Normalize at the smallest measured cluster. Fit on training rows only."""
    x = np.asarray(counts, float) / counts[0]
    y = np.asarray(totals, float) / totals[0]
    t = target / counts[0]
    predictions = {}
    # Relative inverse efficiency: x/y - 1 = a(x-1) + b*x*(x-1).
    for name, size in [('Amdahl', 1), ('USL', 2)]:
        design = np.column_stack((x-1, x*(x-1)))[:, :size]
        coef, _ = nnls(design, x/y-1)
        penalty = np.dot(coef, [t-1, t*(t-1)][:size])
        predictions[name] = t / (1 + penalty)
    for name, degree in [('Linear', 1), ('Quadratic', 2)]:
        predictions[name] = np.polyval(np.polyfit(x, y, degree), t)
    predictions['Ideal doubling'] = y[-1] * t / x[-1]
    return {k: float(v * totals[0]) for k, v in predictions.items()}


def evaluate(counts, rates):
    totals = np.array(counts) * np.array(rates)
    return forecast(counts[:-1], totals[:-1], counts[-1]), totals[-1]


def main():
    with open('zeco.csv') as src:
        reader = csv.reader(src)
        counts = list(map(int, next(reader)[1:]))
        cases = {r[0]: list(map(int, r[1:])) for r in reader}
    errors = {}
    with open('holdout.csv', 'w', newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(['case', 'model', 'actual_total', 'forecast_total', 'absolute_error_pct'])
        for case, rates in cases.items():
            predicted, actual = evaluate(counts, rates)
            for model, value in predicted.items():
                error = 100 * abs(value/actual - 1)
                errors.setdefault(model, []).append(error)
                writer.writerow([case, model, actual, round(value, 2), round(error, 4)])
    with open('summary.csv', 'w', newline='') as dst:
        writer = csv.writer(dst)
        writer.writerow(['model', 'MAPE_pct', 'median_APE_pct', 'max_APE_pct',
                         'omit_one_min_MAPE', 'omit_one_max_MAPE'])
        for model, values in errors.items():
            omit = [np.mean(np.delete(values, i)) for i in range(len(values))]
            writer.writerow([model, *[round(v, 3) for v in
                            (np.mean(values), np.median(values), max(values), min(omit), max(omit))]])
    with open('inference.csv') as src, open('inference-results.csv', 'w') as dst:
        writer = csv.writer(dst)
        writer.writerow(['row', 'GPU_seconds_per_1000_generated_tokens'])
        for row in csv.DictReader(src):
            writer.writerow([row['row'], round(1000*int(row['gpus'])/float(row['tok_s']), 4)])
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'pdf.fonttype': 42})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout='constrained')
    for ax, length in zip(axes, ('16k', '32k')):
        for method, color in zip(['LASP2','ZeCO','GLA'], ['#b54a19','#006b72','#414997']):
            rates = cases[method+'-'+length]
            ax.plot(range(6), 100*np.array(rates)/rates[0], 'o-', label=method, color=color)
        ax.set(xticks=range(6), xticklabels=counts, ylim=(30,110), xlabel='GPUs',
               ylabel='Per-GPU throughput (% of 8-GPU rate)', title=length+' sequence')
        ax.grid(axis='y', alpha=.24)
        ax.legend(frameon=False)
    for ext in ['pdf','png']:
        fig.savefig('scaling.'+ext, dpi=240)
    fig, ax = plt.subplots(figsize=(10,4.5), layout='constrained')
    matrix = np.array(list(errors.values()))
    ax.imshow(matrix, cmap='Blues', aspect='auto', vmin=0)
    for (i,j), v in np.ndenumerate(matrix):
        ax.text(j,i,f'{v:.1f}%',ha='center',va='center',color='white' if v>matrix.max()*.58 else '#122437')
    ax.set(xticks=range(len(cases)), xticklabels=list(cases), yticks=range(len(errors)),
           yticklabels=list(errors), title='256-GPU forecast error   |   Absolute percentage, lower is better')
    for ext in ['pdf','png']:
        fig.savefig('errors.'+ext,dpi=240)


if __name__ == '__main__':
    main()
