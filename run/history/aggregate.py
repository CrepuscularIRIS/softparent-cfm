import pandas as pd
from paths import REPORTS as P

raw = pd.concat(
    [pd.read_csv(P / f"pairs_{seed}.csv") for seed in [1127, 2127, 3127]], ignore_index=True
)
assert len(raw) == 360 and not raw.duplicated(["id", "condition", "year", "seed"]).any()
raw.to_csv(P / "paired.csv", index=False)
groups = ["PD19TT02", "PD20JT01", "PD18PR03", "PD19MH02", "PD19T201", "AG_MCMI_22_02"]
cols = [
    "reg_depth",
    "flow_depth",
    "reg_area",
    "flow_area",
    "map_area",
    "reg_patch",
    "flow_patch",
    "map_patch",
    "depth_delta",
    "area_delta",
]
out = []
byrate = []
for (year, seed), r in raw.groupby(["year", "seed"]):
    for subset in ["initial", "extra", "all"]:
        a = r if subset == "all" else r[r.subset == subset]
        for omit in ["none"] + list(a.group.unique()):
            h = a[a.group != omit]
            for unit in ["window", "cruise"]:
                for rate in ["all"] + list(a.condition.unique()):
                    t = h if rate == "all" else h[h.condition == rate]
                    b = t.groupby("group" if unit == "cruise" else "id")[cols].mean().mean()
                    rec = dict(
                        year=year,
                        seed=seed,
                        subset=subset,
                        unit=unit,
                        omit=omit,
                        rate=rate,
                        windows=t.id.nunique(),
                        cruises=t.group.nunique(),
                        **b.to_dict(),
                        depth_pct=(b.flow_depth / b.reg_depth - 1) * 100,
                        area_pct=(b.flow_area / b.reg_area - 1) * 100,
                    )
                    (out if rate == "all" else byrate).append(rec)
df = pd.DataFrame(out)
df.to_csv(P / "sensitivity.csv", index=False)
rt = pd.DataFrame(byrate)
rt.to_csv(P / "by_rate.csv", index=False)
s = df[df.year == 2014]
print(
    s[(s.unit == "window") & ((s.subset == "all") | (s.omit == "none"))][
        ["seed", "subset", "omit", "depth_delta", "area_delta", "depth_pct"]
    ]
    .round(3)
    .to_string(index=False)
)
v = s[(s.subset == "all")]
summary = v.groupby(["unit", "omit"])[["depth_delta", "area_delta"]].agg(["mean", "std", "max"])
print(summary.round(3).to_string())
print(
    rt[(rt.year == 2014) & (rt.subset == "all") & (rt.unit == "window") & (rt.omit == groups[-1])]
    .pivot(index="seed", columns="rate", values="area_delta")
    .round(3)
)
print(raw[raw.year == 2014].groupby(["seed", "group"]).area_delta.mean().unstack().round(3))
summary.to_csv(P / "seed_summary.csv")
