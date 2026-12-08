"""Add the review-date model (src/dates.py) and the review-metadata model (src/meta.py) to the reranker scores and
write the final ranking.

Score files are scripts/rerank.py outputs over the same candidates. As in scripts/ensemble.py, each reranker is
z-normalised per query and the models are summed 1:1; the text score is z(sum) + weight * z(first stage). The final
score is text + date_weight * date score + meta_weight * metadata score (--meta_weight 0: dates only); with
--dual_temperature T > 0 the final scores of all queries are then normalised by dual softmax (src/dual.py).
  test: date model fitted on all 20k train instances; writes <out_dir>/<studentID>_final.csv
        python scripts/date_rerank.py --scores A/scores_test.npz B/scores_test.npz --student_id <id>
  dev:  date model fitted on the 16k split only. Dev answers are never train answers, so two cases are reported:
        exact      - train16k answers use their known dates and metadata, the dev answer does not (a test query whose answer is
                     not a train product);
        simulated  - 2 reviews of each dev instance act as its product's known reviews and the other 3 as the query
                     (a test query whose answer is a train product; weaker than the real 5-vs-5 case).
        python scripts/date_rerank.py --split dev --scores A/scores_dev.npz B/scores_dev.npz
"""
import os

# one BLAS thread, so the floating-point sums (and the CSV) are identical on every run
for _var in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import dates, dual, meta  # noqa: E402
from src.data import load_all, load_split  # noqa: E402
from src.rerank import zscore  # noqa: E402
from src.submission import write_submission  # noqa: E402
from src.utils import set_seed  # noqa: E402

TRAIN_SHARE = 0.4  # share of the catalog that is a train answer (20,000 of 50,000), for the simulated dev mix


def text_scores(paths, weight):
    files = [np.load(p) for p in paths]
    ref = files[0]
    for p, f in zip(paths[1:], files[1:]):
        assert list(f["query_ids"]) == list(ref["query_ids"]), f"{p}: query order differs from {paths[0]}"
        assert (f["cand_idx"] == ref["cand_idx"]).all(), f"{p}: candidates differ from {paths[0]}"
    k = ref["rerank_score"].shape[1]
    z = zscore(sum(zscore(f["rerank_score"]) for f in files)) + weight * zscore(ref["first_score"][:, :k])
    return list(ref["query_ids"]), ref["cand_idx"][:, :k].astype(np.int64), z


def top10(cand_idx, s):
    return np.take_along_axis(cand_idx, np.argsort(-s, 1, kind="stable")[:, :10], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--split_file", default="splits/split_seed42.json")
    ap.add_argument("--scores", nargs="+", required=True, help="scores_<split>.npz files written by scripts/rerank.py")
    ap.add_argument("--split", choices=("dev", "test"), default="test")
    ap.add_argument("--weight", type=float, default=0.25, help="first-stage weight in the text score")
    ap.add_argument("--date_weight", type=float, default=0.5)
    ap.add_argument("--meta_weight", type=float, default=0.4)
    ap.add_argument("--dual_temperature", type=float, default=0.0, help="dual softmax temperature (0: off)")
    ap.add_argument("--out_dir", default="outputs/date_final")
    ap.add_argument("--student_id", default="studentID")
    args = ap.parse_args()
    set_seed()

    catalog, train, test = load_all(args.data_dir)
    qids, cand_idx, z = text_scores(args.scores, args.weight)
    pos = {c["item_id"]: i for i, c in enumerate(catalog)}
    w = args.date_weight

    if args.split == "dev":
        fit_part, dev = load_split(train, args.split_file)
        assert qids == [x["query_id"] for x in dev], "score files do not match the dev split"
        model = dates.fit(catalog, fit_part, pos)
        print("hyper-parameters:", {k: round(v, 4) for k, v in model["hyper"].items()}, flush=True)
        gold = np.array([pos[x["item_id"]] for x in dev])
        is_gold = cand_idx == gold[:, None]
        T = dates.review_dates(dev)
        hit = lambda s: (top10(cand_idx, s) == gold[:, None]).any(1)  # noqa: E731
        boot = np.random.default_rng(0).integers(0, len(dev), (2000, len(dev)))

        def line(name, h, ref):
            d = h.astype(float) - ref
            b = d[boot].mean(1)
            return (f"{name:<48} R@10 {h.mean():.4f} ({d.mean() * 100:+.2f}%p CI [{np.percentile(b, 2.5) * 100:+.2f}, "
                    f"{np.percentile(b, 97.5) * 100:+.2f}], gained {int((d > 0).sum())}, lost {int((d < 0).sum())})")

        text = hit(z)
        mw = args.meta_weight
        mm = meta.fit(fit_part, pos, len(catalog))
        print("metadata concentration s:", {k: round(v["s"], 2) for k, v in mm.items()})
        Q = meta.field_codes(dev)
        Q3 = {k: (c[:, 2:], n) for k, (c, n) in Q.items()}
        print(f"dev K={cand_idx.shape[1]}, date_weight {w}, meta_weight {mw}: text only R@10 {text.mean():.4f}")
        # the shared metadata prior gives every product without known reviews the same score
        pred = hit(z + w * dates.score(model, T, cand_idx))
        exact_d = hit(z + w * dates.score(model, T, cand_idx, model["known"], hide=is_gold))
        exact = hit(z + w * dates.score(model, T, cand_idx, model["known"], hide=is_gold)
                    + mw * meta.score(mm, Q, cand_idx, hide=is_gold))
        print(line("predicted dates only", pred, text))
        print(line("exact, dates, vs text", exact_d, text))
        print(line("exact, dates + metadata, vs text", exact, text))
        print(line("exact, metadata gain over dates", exact, exact_d))
        # simulation: first 2 stored reviews = known reviews of the dev product, last 3 = the query
        kn, kmean, kss = (a.copy() for a in model["known"])
        kn[gold], kmean[gold], kss[gold] = dates.stats(T[:, :2])
        sim_known = {}
        for name, m in mm.items():
            sim_known[name] = m["known"].copy()
            sim_known[name][gold] = meta.counts(Q[name][0][:, :2], Q[name][1])
        s0 = hit(z + w * dates.score(model, T[:, 2:], cand_idx))
        res = {}
        for tag, hide in (("in", None), ("out", is_gold)):
            d = z + w * dates.score(model, T[:, 2:], cand_idx, (kn, kmean, kss), hide=hide)
            res[tag] = hit(d), hit(d + mw * meta.score(mm, Q3, cand_idx, known=sim_known, hide=hide))
        print(line("simulated 2v3, answer is a train product, dates", res["in"][0], s0))
        print(line("simulated 2v3, answer is a train product, dates + metadata", res["in"][1], s0))
        print(line("simulated 2v3, answer not a train product, dates", res["out"][0], s0))
        print(line("simulated 2v3, answer not a train product, dates + metadata", res["out"][1], s0))
        draw = np.random.default_rng(1).random((200, len(dev))) < TRAIN_SHARE
        for i, name in ((0, "dates"), (1, "dates + metadata")):
            mix = np.where(draw, res["in"][i], res["out"][i]).mean(1)
            print(f"simulated 2v3, {int(TRAIN_SHARE * 100)}% of answers are train products, {name}: R@10 {mix.mean():.4f} "
                  f"(vs text {(mix.mean() - text.mean()) * 100:+.2f}%p)")
        if args.dual_temperature:
            t = args.dual_temperature
            dual_hit = lambda s: hit(dual.dual_softmax(cand_idx, s, t, len(catalog)))  # noqa: E731
            exact_s = (z + w * dates.score(model, T, cand_idx, model["known"], hide=is_gold)
                       + mw * meta.score(mm, Q, cand_idx, hide=is_gold))
            print(line(f"exact, + dual softmax T={t}, vs dates + metadata", dual_hit(exact_s), exact))
            res_d = {}
            for tag, hide in (("in", None), ("out", is_gold)):
                res_d[tag] = dual_hit(z + w * dates.score(model, T[:, 2:], cand_idx, (kn, kmean, kss), hide=hide)
                                      + mw * meta.score(mm, Q3, cand_idx, known=sim_known, hide=hide))
            mix0 = np.where(draw, res["in"][1], res["out"][1]).mean(1)
            mix1 = np.where(draw, res_d["in"], res_d["out"]).mean(1)
            print(f"simulated 2v3, {int(TRAIN_SHARE * 100)}% of answers are train products, + dual softmax T={t}: "
                  f"R@10 {mix1.mean():.4f} (vs dates + metadata {(mix1.mean() - mix0.mean()) * 100:+.2f}%p)")
        return

    assert qids == [x["query_id"] for x in test], "score files do not match the test queries"
    model = dates.fit(catalog, train, pos)
    print("hyper-parameters:", {k: round(v, 4) for k, v in model["hyper"].items()}, flush=True)
    s = z + w * dates.score(model, dates.review_dates(test), cand_idx, model["known"])
    if args.meta_weight:
        mm = meta.fit(train, pos, len(catalog))
        print("metadata concentration s:", {k: round(v["s"], 2) for k, v in mm.items()}, flush=True)
        s = s + args.meta_weight * meta.score(mm, meta.field_codes(test), cand_idx)
    if args.dual_temperature:
        s = dual.dual_softmax(cand_idx, s, args.dual_temperature, len(catalog))
    item_ids = np.array([c["item_id"] for c in catalog])
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = write_submission(out / f"{args.student_id}_final.csv", qids, item_ids[top10(cand_idx, s)].tolist(), item_ids)
    (out / "run_config.json").write_text(json.dumps({"scores": args.scores, "weight": args.weight, "date_weight": w,
                                                     "meta_weight": args.meta_weight,
                                                     "dual_temperature": args.dual_temperature,
                                                     "hyper": model["hyper"]}, indent=2))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
