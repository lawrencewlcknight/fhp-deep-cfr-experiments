"""Equal-weight direct-play estimates with separate play and training uncertainty."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy.stats import t

from experiments.fhp.retrospective_sd_cfr_internal_evaluation import run as league

from .inputs import CHECKPOINTS, SEEDS, checksum
from .schedule import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, LABELS, contrasts, seed_pairs


def matchups(rows):
    groups = defaultdict(list)
    for row in rows:
        task = row["task"]
        if task["stage"] != "production":
            raise ValueError("Only production matches can be scored")
        groups[task["cell_id"]].append(row)
    cells = []
    for group in groups.values():
        task = group[0]["task"]
        cell = dict(contrast=task["contrast"], cell_id=task["cell_id"])
        for side, key in (("left", "policy_a"), ("right", "policy_b")):
            r = task[key]
            cell[side] = LABELS[r["experiment"]]
            for name in ("seed", "nominal_hours", "observed_hours", "iterations", "nodes", "sha256"):
                cell[f"{side}_{name}"] = r[name]
        cells.append(dict(**cell, **league.pool_shards(group)))
    return cells


def cross_statistics(matrix):
    # Reset to the same stream at each horizon to reuse the exact row and column draws.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    m, n = matrix.shape
    a = rng.integers(0, m, (BOOTSTRAP_DRAWS, m))
    b = rng.integers(0, n, (BOOTSTRAP_DRAWS, n))
    means = matrix[a[:, :, None], b[:, None, :]].mean(axis=(1, 2))
    omitted = {}
    for axis, exp in enumerate((15, 11)):
        for i, seed in enumerate(SEEDS[exp]):
            omitted[f"{LABELS[exp]} seed {seed}"] = float(np.delete(matrix, i, axis=axis).mean())
    return np.quantile(means, [0.025, 0.975]), omitted


def summarise(cells, scope):
    summaries, exclusions = [], []
    for c in contrasts(scope):
        group = [x for x in cells if x["contrast"] == c["id"]]
        pairs = seed_pairs(c)
        by_pair = {(x["left_seed"], x["right_seed"]): x for x in group}
        if (len(group) != len(pairs) or set(by_pair) != set(pairs)
                or any(x["duplicate_pairs"] != c["pairs_per_match"] for x in group)):
            raise ValueError(f"Incomplete or duplicate matchups for {c['id']}")
        scores = np.array([by_pair[p]["mean_mbb_per_hand"] for p in pairs])
        mean = float(scores.mean())
        mc_se = math.sqrt(sum(x["mc_se_mbb_per_hand"] ** 2 for x in group)) / len(group)
        if not np.isfinite(scores).all() or not math.isfinite(mc_se):
            raise ValueError("Non-finite match scores")
        mc_lo, mc_hi = mean - 1.96 * mc_se, mean + 1.96 * mc_se
        temporal = c["pairing"] == "same_seed"
        if temporal:
            method = "paired Student t"
            seed_se = float(scores.std(ddof=1) / math.sqrt(len(scores)))
            half = float(t.ppf(0.975, len(scores) - 1)) * seed_se
            lo, hi = mean - half, mean + half
        else:
            method, seed_se = "row and column bootstrap", None
            (lo, hi), omitted = cross_statistics(scores.reshape(len(SEEDS[15]), len(SEEDS[11])))
            exclusions.extend(dict(contrast=c["id"], omitted=key, mean_mbb_per_hand=value)
                              for key, value in omitted.items())
        decision = ""
        if c["primary"]:
            decision = "Inconclusive"
            if min(mc_lo, lo, *omitted.values()) > 0:
                decision = LABELS[15]
            elif max(mc_hi, hi, *omitted.values()) < 0:
                decision = LABELS[11]
        summaries.append(dict(
            contrast=c["id"], primary=c["primary"], temporal=temporal,
            left=LABELS[c["left_experiment"]], right=LABELS[c["right_experiment"]],
            left_hours=c["left_hours"], right_hours=c["right_hours"],
            left_seeds=len(SEEDS[c["left_experiment"]]), right_seeds=len(SEEDS[c["right_experiment"]]),
            matchups=len(group), hands=sum(x["hands"] for x in group),
            mean_mbb_per_hand=mean, mc_se_mbb_per_hand=mc_se, mc_low=mc_lo, mc_high=mc_hi,
            seed_method=method, seed_se_mbb_per_hand=seed_se, seed_low=float(lo), seed_high=float(hi),
            decision=decision,
        ))
    if len(cells) != sum(s["matchups"] for s in summaries):
        raise ValueError("Unexpected matchup")
    return summaries, exclusions


def narrative(summaries):
    primary = next(s for s in summaries if s["primary"])
    final = [s for s in summaries if s["temporal"] and (s["left_hours"], s["right_hours"]) == (72, 60)]
    lines = [
        "# FHP SD-CFR direct play", "",
        f"**72-hour comparison — {primary['decision']}.** Rich inputs scored "
        f"{primary['mean_mbb_per_hand']:+.2f} mbb/hand against the Steinberger-aligned policies "
        "across 15 seed pairings.", "",
    ]
    if final:
        lines.extend(["**Final twelve hours.** The 72-hour policies scored "
                      + " and ".join(f"{s['mean_mbb_per_hand']:+.2f} mbb/hand ({s['left']}, "
                                     f"{s['matchups']} seeds)" for s in final)
                      + " against their own 60-hour predecessors.", ""])
    lines.extend(["Positive margins favour rich inputs between implementations and the later policy "
                  "within a training run. All values are in mbb/hand.", ""])
    for temporal in (False, True):
        group = [s for s in summaries if s["temporal"] == temporal]
        if not group:
            continue
        lines.extend([
            "## Later policy against its earlier self" if temporal else "## Rich inputs against Steinberger-aligned",
            "", "| Training hours | Matchups | Mean | Play SE | Play 95% interval | Seed 95% interval |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for s in sorted(group, key=lambda x: (x["left"], x["left_hours"], x["right_hours"])):
            name = (f"{s['left']} {s['left_hours']} vs {s['right_hours']}" if temporal
                    else str(s["left_hours"]))
            lines.append(
                f"| {name} | {s['matchups']} | {s['mean_mbb_per_hand']:+.2f} | "
                f"{s['mc_se_mbb_per_hand']:.2f} | [{s['mc_low']:.2f}, {s['mc_high']:.2f}] | "
                f"[{s['seed_low']:.2f}, {s['seed_high']:.2f}] |"
            )
        lines.append("")
    lines.extend([
        "The play intervals describe duplicate-deal sampling. Seed intervals use a row and column "
        "bootstrap for comparisons between implementations and a paired t interval within runs. "
        "Only the 72-hour comparison between implementations determines the recommendation. "
        "It requires both intervals and all eight leave-one-seed-out means to favour the same side. "
        "Secondary intervals are pointwise and exploratory.", "",
        "The comparison covers these two implementations at nominal training horizons. "
        "A direct-play margin cannot establish exploitability or convergence.", "",
    ])
    return "\n".join(lines)


def plots(cells, summaries, folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    primary = next(s for s in summaries if s["primary"])
    values = {(x["left_seed"], x["right_seed"]): x["mean_mbb_per_hand"]
              for x in cells if x["contrast"] == primary["contrast"]}
    scores = np.array([[values[a, b] for b in SEEDS[11]] for a in SEEDS[15]])
    fig, ax = plt.subplots(figsize=(7.4, 3.8), layout="constrained")
    limit = max(float(np.abs(scores).max()), 0.01)
    image = ax.imshow(scores, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for (i, j), value in np.ndenumerate(scores):
        ax.text(j, i, f"{value:+.2f}", ha="center", va="center",
                color="white" if abs(value) > 0.55 * limit else "#192536")
    ax.set_xticks(range(5), SEEDS[11])
    ax.set_yticks(range(3), SEEDS[15])
    ax.set(xlabel="Steinberger-aligned training seed", ylabel="Rich-input training seed",
           title="Rich-input margin after 72 hours")
    fig.colorbar(image, ax=ax, label="mbb/hand")
    fig.savefig(folder / "direct_play_72h.png", dpi=200)
    plt.close(fig)
    cross = sorted((s for s in summaries if not s["temporal"]), key=lambda s: s["left_hours"])
    if len(cross) == 1:
        return
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    hours = np.array([s["left_hours"] for s in cross])
    ax.axhline(0, color="#8c949b", lw=1)
    for key, offset, color, title in (("mc", -0.7, "#15607b", "Play"),
                                       ("seed", 0.7, "#b54f18", "Training seeds")):
        ax.vlines(hours + offset, [s[key + "_low"] for s in cross],
                  [s[key + "_high"] for s in cross], color=color, lw=2)
        ax.scatter(hours + offset, [s["mean_mbb_per_hand"] for s in cross], color=color,
                   label=f"{title} (95% interval)")
    ax.set_xticks(hours)
    ax.set(xlabel="Nominal active training hours", ylabel="Rich-input margin (mbb/hand)",
           title="Rich inputs against Steinberger-aligned policies")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    fig.savefig(folder / "direct_play_by_hour.png", dpi=200)
    plt.close(fig)


def publish(rows, output, spec):
    from deep_cfr_poker.sd_cfr_disk import write_json

    cells = matchups(rows)
    summaries, exclusions = summarise(cells, spec["scope"])
    folder = output / "analysis"
    folder.mkdir(exist_ok=True)
    league.write_csv(folder / "matchups.csv", cells)
    league.write_csv(folder / "checkpoints.csv", CHECKPOINTS)
    league.write_csv(folder / "comparisons.csv", summaries)
    league.write_csv(folder / "leave_one_out.csv", exclusions)
    write_json(folder / "summary.json", summaries)
    (folder / "analysis_summary.md").write_text(narrative(summaries))
    plots(cells, summaries, folder)
    write_json(output / "SUCCESS.json", dict(
        protocol_sha256=league.digest(spec), shards=len(rows),
        hands=sum(cell["hands"] for cell in cells),
        result_digest=league.digest([r["result_sha256"] for r in rows]),
        analysis={p.name: checksum(p) for p in sorted(folder.iterdir()) if p.is_file()},
    ))
