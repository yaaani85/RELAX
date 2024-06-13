import math

average = "macro"
targets_list: list[set[int]] = [{3}, {3}, {4, 6}, {8}]
proto_ranking: list[set[int]] = [{2, 5, 7}, {0}, {4}, {1, 3, 6, 8, 9}]
results: dict[str, dict[int, dict[str, float]]] = {"o": {0: {}, 1: {}, 2: {}, 3: {}}, "r": {0: {}, 1: {}, 2: {}, 3: {}}, "p": {0: {}, 1: {}, 2: {}, 3: {}}}

for belief in ["o", "r", "p"]:
    for query, targets in enumerate(targets_list):
        ranking: list[int] = []
        for group in proto_ranking:
            top = group.intersection(targets)
            bottom = group - top
            if belief == "o":
                ranking += list(top)
                ranking += list(bottom)
            elif belief == "r":  # This is naive, but works in this simple case where len(bottom) is even for all groups containing targets
                split_index = math.floor(len(list(bottom)) / 2)
                ranking += list(bottom)[:split_index]
                ranking += list(top)
                ranking += list(bottom)[split_index:]
            elif belief == "p":
                ranking += list(bottom)
                ranking += list(top)
        ranks: list[int] = []
        rank = 1
        hits_at1 = 0
        hits_at3 = 0
        hits_at5 = 0
        hits_at10 = 0
        for i, entity in enumerate(ranking):
            if entity in targets:
                ranks.append(rank)
                if i < 1:
                    hits_at1 += 1
                if i < 3:
                    hits_at3 += 1
                if i < 5:
                    hits_at5 += 1
                if i < 10:
                    hits_at10 += 1
            else:
                rank += 1
        count = len(ranks)
        results[belief][query]["mean rank"] = sum(ranks) / count
        reciprocal_ranks = [1 / rank for rank in ranks]
        results[belief][query]["MRR"] = sum(reciprocal_ranks) / count
        results[belief][query]["hits_at1"] = hits_at1 / count
        results[belief][query]["hits_at3"] = hits_at3 / count
        results[belief][query]["hits_at5"] = hits_at5 / count
        results[belief][query]["hits_at10"] = hits_at10 / count

for belief, queries in results.items():
    print(belief)
    means = {"num": 0, "mean rank": .0, "MRR": .0, "hits_at1": .0, "hits_at3": .0, "hits_at5": .0, "hits_at10": .0}
    normalizer = .0
    for query, stats in queries.items():
        for key in results[belief][query].keys():
            if average == "macro":
                means[key] += results[belief][query][key]
            elif average == "micro":
                means[key] += results[belief][query][key] * len(targets_list[query])
        if average == "macro":
            normalizer += 1
        elif average == "micro":
            normalizer += len(targets_list[query])
    means["num"] = normalizer**2  # Square to counteract the subsequent division

    for key, val in means.items():
        means[key] = val / normalizer
        print(key, means[key])
