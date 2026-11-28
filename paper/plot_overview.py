"""Publication plot of saved paired validation gaps; no new model evaluation."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE.parent / ".cache/paper-tooling/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

SOURCE = HERE.parent / "results/grouping_repair_curve/summary.json"


def main():
    study = json.loads(SOURCE.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "savefig.dpi": 180})
    assert study['status']=='completed' and len(study['results'])==18
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.35), layout="constrained")
    policies = [("role_100_0", "Roles preserved", "#26798e", "o"),
                ("free_100_0", "Roles free", "#bd641f", "^")]
    exported={}
    for ax, (dataset,title) in zip(axes, [('cifar10','CIFAR-10 / ResNet-20'),('eurosat','EuroSAT / CNN6')]):
        lookup={(r['seed'],r['case']):r for r in study['results'] if r['dataset']==dataset}
        exported[dataset]={}
        for case, label, color, marker in policies:
            values=[]
            for seed in (2026,2027,2028):
                def curve(c):
                    r=lookup[seed,c]
                    assert [h['epoch'] for h in r['history']]==list(range(1,31))
                    return np.array([r['snapshots'][0]['metrics']['validation']['accuracy']]+
                                    [h['validation']['accuracy'] for h in r['history']])*100
                values.append(curve('original')-curve(case))
            values=np.array(values)
            exported[dataset][case]=values.tolist()
            for row in values:
                ax.plot(range(31), row, color=color, alpha=.25, linewidth=.7)
            ax.plot(range(31), values.mean(0), color=color, marker=marker, markevery=[0,1,3,10,30],
                    linewidth=1.7, markersize=3, label=label)
        ax.axhline(0, color=".45", linewidth=.6, linestyle='--')
        ax.set_xticks([0,3,10,20,30])
        ax.set_xlabel('Repair epoch (common 30-epoch schedule)')
        ax.set_xlim(-.4,30.4)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.18)
    axes[0].set_ylabel("Original minus mixed accuracy (pp)")
    legend = [Line2D([0], [0], color=c, marker=m, label=l) for _, l, c, m in policies]
    axes[0].legend(handles=legend, loc="upper right", frameon=False, fontsize=8)
    folder = HERE / "figures"
    folder.mkdir(exist_ok=True)
    pdf = folder / "grouping_gaps.pdf"
    fig.savefig(pdf, metadata={"Creator": "paper/plot_overview.py", "CreationDate": None,
                              "ModDate": None, "Author": ""})
    plt.close(fig)
    manifest = {"source": str(SOURCE.relative_to(HERE.parent)).replace("\\", "/"),
                "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "descriptive_only": True, "new_inference": False, 'epochs':list(range(31)),
                'seed_gaps_pp':exported, 'source_seeds':[2026,2027,2028]}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Rendered all31saved points of each paired30epoch repair trajectory.")


if __name__ == "__main__":
    main()
