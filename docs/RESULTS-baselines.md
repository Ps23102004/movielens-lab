# Baseline results (ml-latest-small)

Command (after `sh scripts/get_data.sh`), run on commit of this file's parent, Python 3.14.8, seed 0:

```
python3 scripts/run_eval.py --data data/ml-latest-small --k 10 --threshold 4.0
```

Output, verbatim:

    data=data/ml-latest-small ratings=100836 movies=9742 k=10 relevant=rating>=4.0
    
    ### global-time (80/20): train=80668 test=20168
    
    | model | users | recall@10 | precision@10 | ndcg@10 | map@10 | hit@10 | coverage | novelty |
    |---|---|---|---|---|---|---|---|---|
    | random | 116 | 0.0009 | 0.0078 | 0.0076 | 0.0023 | 0.0690 | 0.1114 | 7.5737 |
    | popularity | 116 | 0.0611 | 0.2776 | 0.3083 | 0.2032 | 0.7155 | 0.0069 | 1.2951 |
    
    ### leave-last-out: train=100226 test=610
    
    | model | users | recall@10 | precision@10 | ndcg@10 | map@10 | hit@10 | coverage | novelty |
    |---|---|---|---|---|---|---|---|---|
    | random | 363 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.3091 | 7.4674 |
    | popularity | 363 | 0.0634 | 0.0063 | 0.0299 | 0.0198 | 0.0634 | 0.0098 | 1.4121 |

## Protocol
- Relevant item = a test rating >= 4.0 on an item the user did not already rate in train. Users with no relevant item are skipped (`users` column = users evaluated).
- Recommendations exclude the user's train items. Coverage = distinct recommended items / 9742 movies. Novelty = mean -log2(share of train users who rated the item), higher = less popular.
- Splits: global-time keeps the earliest 80% of ratings (ties at the cutoff go to train; test ts strictly after train ts). Leave-last-out holds out each user's latest rating (one test item per user, users with one rating stay in train).
- (user,item) duplicates are collapsed to the latest rating before splitting (none exist in ml-latest-small, so this does not change these numbers).

## Reading the numbers (what is and is not supported)
- Global-time evaluates only 116 of 610 users: most users rate in one short burst, so few have ratings after the cutoff. Popularity's high precision there partly reflects late-period popular items being still popular; the 116-user sample is small and has no confidence interval here.
- Leave-last-out has 1 test item per user and 363 users with a relevant item, so recall = hit rate and the numbers are noisy: the binomial standard error on 0.063 is about 0.013 (sqrt(0.063 x 0.937 / 363)), so the 95% interval is roughly +-0.025. Random's 0.0000 is consistent with 10 / 9.7k chance per user, not a bug.
- Leave-last-out caveat 1, ties: for 94 of the 610 users the latest timestamp is shared by several ratings (users who rated in one batch). Which of them becomes the test item is decided by the highest item id (`(ts, item)` sort), not by anything the user did, so for those users "the last thing they rated" is partly arbitrary.
- Leave-last-out caveat 2, future information: the split is per user, not global. Train still holds other users' ratings made after this user's test rating (for the median user about half of all train ratings, 50%, are later than that user's test rating; range 0% to 99.9%), so popularity is counted on ratings that, in a live system, would not exist yet at prediction time. Popularity's number here is therefore optimistic relative to a deployed setting. The global-time split does not have this leak.
- Single run of a single seed for random; no significance tests were run. These are baselines to beat, nothing more.
- MovieLens explicit ratings, not Amazon/Prime data.
