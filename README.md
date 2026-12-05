# Movie Recommendation System (MovieLens)

A collaborative-filtering recommender built on the MovieLens `ml-latest-small` ratings. It recommends the top **unseen** movies for a user from **user similarity** computed on a user-item rating matrix, and is evaluated with **Precision@K** against strong baselines, bootstrap confidence intervals, other random splits and a temporal split.

Built as **a Level 2 Machine Learning task** of the Elevvo Internship Program.

**Headline results (test set, 602 evaluation users)**
- **User-based collaborative filtering** reaches **Precision@10 = 0.1645** (95% CI 0.1498-0.1782), against **0.1206** for the popularity baseline: **+36%**, and better in 100% of bootstrap resamples.
- Item-based filtering and SVD are statistically indistinguishable from popularity (0.1252 and 0.1208).
- The oracle ceiling is **0.701**, because most users have fewer than 10 liked movies hidden. Random recommendation scores 0.0017.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Key Findings](#key-findings)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Author](#author)

---

## Project Overview

**What this project covers**
- A user-item matrix, cosine similarity on mean-centred ratings, and user-based collaborative filtering (the core requirement)
- Bonus: item-based collaborative filtering and matrix factorisation (PureSVD and ALS with biases)
- Strong baselines: random, popularity, and a damped (shrunk) average rating
- Per-user holdout evaluation with **Precision@K**, Recall@K, NDCG, an oracle ceiling, catalogue coverage and popularity bias
- Hyperparameter tuning on a validation split carved from the training data only, with the test set used once
- Bootstrap confidence intervals, paired model comparisons, user-activity segments, other random splits and a temporal split
- Rating accuracy (RMSE) next to ranking quality, to show they disagree

**Tech stack:** Python 3.12, NumPy, pandas, SciPy, scikit-learn, matplotlib, Jupyter

---

## Dataset

- **Source:** [MovieLens `ml-latest-small`](https://grouplens.org/datasets/movielens/latest/) (GroupLens Research, University of Minnesota)
- **Ratings:** 100,836 explicit ratings from 0.5 to 5.0 stars in half-star steps, by **610 users**
- **Movies:** 9,742 listed in `movies.csv`, of which **9,724 have at least one rating**
- **Density:** 1.70% of the user-movie matrix is observed (98.3% missing)
- **Period:** March 1996 to September 2018. Every user rated at least 20 movies. No demographics. `tags.csv` (3,683 tag applications) and `links.csv` are not used by the models.
- **Dataset statistics:** TODO (paste the Section 2 printout: mean rating, movies with exactly one rating, share of ratings on the top 10% of movies)

> The dataset is **not included** in this repository. It is licensed by GroupLens for non-commercial research and education. The notebook downloads it automatically, or place the `ml-latest-small` folder next to the notebook.

---

## Approach

1. **Matrix and splits.** Each user's ratings are split per user: 80% train, 20% test. 15% of the training part is held out as a validation set used only for tuning. This gives 80,672 training ratings (68,576 core + 12,096 validation) and 20,164 test ratings.
2. **Relevance.** A held-out rating of 4.0 or more means the user liked the movie. Candidates are all movies the user has not rated in training. A recommended movie the user never rated counts as a miss, so absolute precision is understated for every model.
3. **Models**
   - **User-kNN:** cosine similarity of mean-centred user vectors, optional shrinkage when users share few ratings, k nearest positive neighbours, two scoring modes (predicted rating with a minimum-support rule, or the weighted sum of neighbours' mean-centred ratings).
   - **Item-kNN:** adjusted-cosine similarity between movies, built in blocks as a sparse neighbour matrix to keep memory modest.
   - **PureSVD:** truncated SVD of the user-mean-centred matrix with missing entries treated as neutral.
   - **MF-ALS:** matrix factorisation by alternating least squares on observed ratings with user and movie biases, ranked by full prediction or by the latent part alone.
   - **Baselines:** random, popularity, damped mean rating.
4. **Tuning** by validation Precision@10 over small grids. All similarity computations use training data only.
5. **Final evaluation:** models refitted on all training ratings and scored once on the test set (602 users with at least one liked held-out movie). Metrics: Precision@5/10/20, Recall@10, NDCG@10, oracle ceiling, coverage and popularity share.
6. **Analysis:** bootstrap confidence intervals over users (1,000 resamples) and paired differences, user-activity segments, RMSE vs ranking, three more random splits and a temporal split with settings held fixed.

---

## Results

### Test-set ranking quality (602 users, oracle ceiling P@10 = 0.701)

| Model | P@5 | P@10 | P@20 | R@10 | NDCG@10 | Catalogue coverage@10 | Share of recs in top-100 movies |
|---|---|---|---|---|---|---|---|
| **User-kNN** | 0.2090 | **0.1645** | 0.1193 | 0.1424 | 0.2189 | 2.4% | 86.5% |
| Item-kNN | 0.1618 | 0.1252 | 0.0936 | 0.0996 | 0.1654 | 12.5% | 39.5% |
| PureSVD | 0.1512 | 0.1208 | 0.0929 | 0.0956 | 0.1576 | 5.0% | 69.9% |
| Popularity | 0.1512 | 0.1206 | 0.0931 | 0.0967 | 0.1603 | 0.6% | 100% |
| Damped mean rating | 0.1492 | 0.1174 | 0.0868 | 0.0946 | 0.1538 | 0.5% | 98.8% |
| MF-ALS | 0.0904 | 0.0809 | 0.0648 | 0.0638 | 0.1085 | 0.7% | 73.5% |
| Random | 0.0020 | 0.0017 | 0.0015 | 0.0016 | 0.0018 | 46.3% | 0.8% |

### Uncertainty (Precision@10, 95% bootstrap CI over users)

| Model | P@10 | CI low | CI high |
|---|---|---|---|
| User-kNN | 0.1645 | 0.1498 | 0.1782 |
| Item-kNN | 0.1252 | 0.1126 | 0.1385 |
| PureSVD | 0.1208 | 0.1085 | 0.1329 |
| Popularity | 0.1206 | 0.1075 | 0.1332 |
| Damped mean rating | 0.1174 | 0.1056 | 0.1289 |
| MF-ALS | 0.0809 | 0.0714 | 0.0899 |
| Random | 0.0017 | 0.0007 | 0.0028 |

| Paired comparison | Mean difference | 95% CI | A better in |
|---|---|---|---|
| User-kNN - Popularity | +0.0439 | +0.0350 to +0.0518 | 100% of resamples |
| User-kNN - Item-kNN | +0.0392 | +0.0272 to +0.0512 | 100% |
| Item-kNN - PureSVD | +0.0045 | -0.0067 to +0.0161 | 81.3% |

### Tuned settings (chosen on validation Precision@10)

| Model | Best settings | Validation P@10 |
|---|---|---|
| User-kNN | k=50, shrink=5, weighted-sum score | 0.0884 |
| Item-kNN | k=20, shrink=20, weighted-sum score | 0.0618 |
| PureSVD | 20 factors | 0.0612 |
| MF-ALS | 10 factors, reg=0.4, full predicted rating | 0.0414 |
| Damped mean | m=100 | 0.0644 |

Validation numbers are lower than test numbers because the validation split hides fewer ratings and the models see less training data, so compare within a table, not across.

### Precision@10 by user activity (training ratings per user)

| Segment | Training ratings | Users | User-kNN | Item-kNN | PureSVD | Popularity | Damped mean | MF-ALS |
|---|---|---|---|---|---|---|---|---|
| Light raters | 16-36 | 201 | 0.0572 | 0.0493 | 0.0388 | 0.0423 | 0.0453 | 0.0313 |
| Medium raters | 37-102 | 202 | 0.1421 | 0.1074 | 0.0916 | 0.0896 | 0.0817 | 0.0564 |
| Heavy raters | 103-2,158 | 199 | 0.2955 | 0.2201 | 0.2332 | 0.2312 | 0.2266 | 0.1558 |

### Rating accuracy vs ranking quality

| Model | RMSE | MAE | P@10 |
|---|---|---|---|
| MF-ALS | 0.8728 | 0.6735 | 0.0809 |
| Bias baseline (global + user + movie) | 0.8733 | 0.6739 | n/a |
| User-kNN | 0.8964 | 0.6820 | 0.1645 |
| Item-kNN | 0.8973 | 0.6786 | 0.1252 |
| PureSVD | 0.9174 | 0.7099 | 0.1208 |
| User mean | 0.9433 | 0.7355 | n/a |
| Movie mean | 0.9725 | 0.7527 | n/a |
| Global mean | 1.0447 | 0.8284 | n/a |

### Robustness: Precision@10 on other splits (settings fixed, no re-tuning)

| Model | Random mean | Random sd | Seed 42 (main) | Seed 1 | Seed 2 | Seed 3 | Temporal split |
|---|---|---|---|---|---|---|---|
| User-kNN | 0.1661 | 0.0044 | 0.1645 | 0.1609 | 0.1678 | 0.1712 | 0.0812 |
| PureSVD | 0.1263 | 0.0051 | 0.1208 | 0.1232 | 0.1307 | 0.1307 | 0.0715 |
| Item-kNN | 0.1252 | 0.0027 | 0.1252 | 0.1217 | 0.1283 | 0.1255 | 0.0733 |
| Popularity | 0.1209 | 0.0020 | 0.1206 | 0.1187 | 0.1236 | 0.1206 | 0.0569 |
| Damped mean rating | 0.1195 | 0.0021 | 0.1174 | 0.1186 | 0.1199 | 0.1223 | 0.0605 |
| MF-ALS | 0.0793 | 0.0056 | 0.0809 | 0.0709 | 0.0821 | 0.0831 | 0.0429 |
| Random | 0.0017 | 0.0003 | 0.0017 | 0.0020 | 0.0019 | 0.0013 | 0.0010 |

### Example recommendations

TODO (paste the Section 11 output: the demo user's top-10 list with what the user did later, and the Toy Story neighbours)

### Visuals

![Dataset overview](images/eda_overview.png)
![Genres](images/eda_genres.png)
![Tuning sensitivity](images/tuning_sensitivity.png)
![Precision@K on the test set](images/test_precision_curves.png)
![Precision@10 by user activity](images/segments_by_activity.png)

---

## Key Findings

- **User-based collaborative filtering is the best model** (Precision@10 0.1645, +36% over popularity, with Precision@5 and NDCG@10 up by a similar margin). It beats popularity in 100% of bootstrap resamples and holds across four random splits (0.161-0.171).
- **Item-kNN and PureSVD do not clearly beat popularity** (0.1252 and 0.1208 against 0.1206), and they are statistically tied with each other. The paired comparison against popularity was run only for User-kNN.
- **The winner is largely personalised popularity.** 86.5% of User-kNN's recommendations fall in the 100 most popular movies and it covers 2.4% of the catalogue, but it picks *which* popular movies suit each user. Item-kNN recommends far more broadly (12.5% coverage, 39.5% blockbusters) at 24% lower precision, a real accuracy-diversity trade-off.
- **Ranking by predicted rating fails on sparse data.** The weighted-sum score beat predicted-rating ranking in every configuration, and rating-mode precision collapsed as neighbourhoods grew. Ranking by raw average rating scored exactly 0.0 on validation, because the highest averages belong to movies with a single 5-star rating.
- **Shrinking similarities is essential for item-based filtering.** Item-kNN validation precision rose from 0.016 to 0.062 as shrinkage went from 0 to 20.
- **Rating accuracy and ranking quality disagree.** MF-ALS has the lowest RMSE (0.8728) but the second-lowest Precision@10. User-kNN has a worse RMSE (0.8964) than a simple bias model (0.8733) yet the best ranking. The ALS latent part was shrunk away by tuning, since its RMSE is almost identical to the bias model's, so this MF-ALS is effectively a bias model.
- **Personalisation helps users with history.** User-kNN's lead over popularity is +0.015 for light raters, +0.053 for medium and +0.064 for heavy raters. Absolute precision rises with activity partly because heavy raters have more liked movies hidden.
- **A temporal split roughly halves every score** (User-kNN 0.166 to 0.081, Popularity 0.121 to 0.057), but User-kNN's relative lead holds (+43%), and Item-kNN and PureSVD also sit above popularity there. The temporal result is a single run.

---

## Project Structure

```
Movie-Recommendation-System/
├── movie_recommender.ipynb      # Full analysis (with outputs)
├── requirements.txt
├── README.md
├── .gitignore
├── images/                      # Figures saved by the notebook
└── results/                     # Result tables (CSV) and run_summary.txt
```

---

## Getting Started

**Prerequisites:** Python 3.12 (avoid pre-release versions), Git, about 4 GB free RAM.

```bash
git clone https://github.com/AbeshuK/Movie-Recommendation-System.git
cd Movie-Recommendation-System
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
```

**Run**
1. Open the notebook and select the `.venv` kernel.
2. Set `FAST_MODE = True` for a quick dry run, or leave it `False` for the full search.
3. Use **Restart and Run All**. The dataset downloads automatically from GroupLens if the `ml-latest-small` folder is missing.

**`requirements.txt`**
```
numpy
pandas
scipy
scikit-learn
matplotlib
ipykernel
jupyter
```

---

## Limitations

- **Offline evaluation measures agreement with past ratings, not user satisfaction.** A recommended movie the user never rated counts as a miss, so absolute precision is understated, and a model that recommends good but unrated movies is penalised.
- **Popularity bias.** Ratings exist only for movies users chose to watch, so offline metrics reward recommending popular movies, and the best model here is mostly personalised popularity.
- **Small data.** 610 users and 602 evaluation users give wide confidence intervals (about 0.015 either side). Differences of one or two points are noise.
- **Several best settings sit on the edge of the search grids** (Item-kNN k=20 and shrink=20, MF-ALS reg=0.4, damped mean m=100). Item-kNN and MF-ALS may be under-tuned, so "User-kNN beats Item-kNN" and "MF-ALS is weak" are provisional.
- **Cold start is not solved.** Held-out ratings on movies with no training rating cannot be recommended by any collaborative model (TODO: share from Section 3). New users and new movies would need content-based or popularity fallbacks.
- **Eight users** have no liked movie in their test set and are excluded from evaluation.
- **No side information** (genres, tags, release year) is used, and the temporal split is one run without an interval.
- User-kNN stores a full user-user matrix, which does not scale to millions of users.

---

## Future Work

- Widen the search grids where the best value sits on the edge, and re-check Item-kNN and MF-ALS
- Hybrid models that use genres and tags, especially for rarely rated movies
- Diversity-aware re-ranking to trade a little precision for broader coverage
- Implicit-feedback models that treat each rating as a "watched" event
- Confidence intervals for the temporal split and an online A/B test

---

## Author

**Abeshu Kebede**
Software Engineer | Machine Learning Intern at Elevvo
Portfolio: [abeshukebede.vercel.app](https://abeshukebede.vercel.app)

---

## Acknowledgments

- Dataset: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems 5, 4: 19:1-19:19. https://doi.org/10.1145/2827872
- GroupLens Research, University of Minnesota
- Elevvo Internship Program for the task design