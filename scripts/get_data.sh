#!/bin/sh
# Downloads MovieLens ml-latest-small (978 KB) from GroupLens into data/ (gitignored; license forbids redistribution).
set -e
mkdir -p data && cd data
[ -d ml-latest-small ] || { curl -fsSLO https://files.grouplens.org/datasets/movielens/ml-latest-small.zip && unzip -q ml-latest-small.zip && rm ml-latest-small.zip; }
ls ml-latest-small
