# Goodreads genre experiment (v1) — reproduction

Matrix: m = 18892 users x n = 9 genres (paper: m = 18892). sigma1 = 22453, sigma2 = 4948 (paper: 22453, 4948).

| genre | users (favourite) | paper | total reviews (k) |
|---|---|---|---|
| romance | 7627 | 7627 | 1044 |
| young-adult | 5061 | 5061 | 869 |
| fantasy, paranormal | 4427 | 4427 | 823 |
| mystery, thriller, crime | 1087 | 1087 | 650 |
| history, historical fiction, biography | 668 | 668 | 320 |
| children | 3 | 3 | 114 |
| comics, graphic | 12 | 12 | 71 |
| non-fiction | 7 | 7 | 47 |
| poetry | 0 | 0 | 14 |

## Part A: notebook replication

| row_order   | tiebreak   | fraction   | target      |   collective_size |   total_pct |   paper_total_pct |   sigma2_tilde |   paper_sigma2_tilde |   k_honest |   k_collective |   minority_pct |   n_worse |
|:------------|:-----------|:-----------|:------------|------------------:|------------:|------------------:|---------------:|---------------------:|-----------:|---------------:|---------------:|----------:|
| quicksort   | argmax     | 1/2        | Children    |              3813 |         9.3 |               9.4 |         5403.1 |                 5447 |          1 |              2 |          277.9 |       891 |
| quicksort   | argmax     | 1/2        | Comics      |              3813 |         8.3 |               7.9 |         5553.6 |                 5609 |          1 |              2 |           62.8 |      1136 |
| quicksort   | argmax     | 1/2        | Non-fiction |              3813 |         9.6 |               9.3 |         5738   |                 5797 |          1 |              2 |          297.7 |       826 |
| quicksort   | argmax     | 1/3        | Children    |              2542 |         9.5 |               9.5 |         4986   |                 4976 |          1 |              2 |          316.3 |       788 |
| quicksort   | argmax     | 1/3        | Comics      |              2542 |         9.5 |               9.5 |         5050.8 |                 5039 |          1 |              2 |          315.1 |       883 |
| quicksort   | argmax     | 1/3        | Non-fiction |              2542 |         9.8 |               9.8 |         5196.7 |                 5185 |          1 |              2 |          301.2 |       621 |
| quicksort   | popular    | 1/2        | Children    |              3813 |         9.3 |               9.4 |         5403.1 |                 5447 |          1 |              2 |          277.9 |       891 |
| quicksort   | popular    | 1/2        | Comics      |              3813 |         8.3 |               7.9 |         5553.6 |                 5609 |          1 |              2 |           62.8 |      1136 |
| quicksort   | popular    | 1/2        | Non-fiction |              3813 |         9.6 |               9.3 |         5738   |                 5797 |          1 |              2 |          297.7 |       826 |
| quicksort   | popular    | 1/3        | Children    |              2542 |         9.5 |               9.5 |         4986   |                 4976 |          1 |              2 |          316.3 |       788 |
| quicksort   | popular    | 1/3        | Comics      |              2542 |         9.5 |               9.5 |         5050.8 |                 5039 |          1 |              2 |          315.1 |       883 |
| quicksort   | popular    | 1/3        | Non-fiction |              2542 |         9.8 |               9.8 |         5196.7 |                 5185 |          1 |              2 |          301.2 |       621 |
| stable      | argmax     | 1/2        | Children    |              3813 |         9.5 |               9.4 |         5370.3 |                 5447 |          1 |              2 |          279.1 |       986 |
| stable      | argmax     | 1/2        | Comics      |              3813 |         7.3 |               7.9 |         5526.9 |                 5609 |          1 |              2 |           69.8 |      1464 |
| stable      | argmax     | 1/2        | Non-fiction |              3813 |         8.8 |               9.3 |         5712.8 |                 5797 |          1 |              2 |          310.5 |      1103 |
| stable      | argmax     | 1/3        | Children    |              2542 |         9.5 |               9.5 |         5078   |                 4976 |          1 |              2 |          314   |       762 |
| stable      | argmax     | 1/3        | Comics      |              2542 |         9.4 |               9.5 |         5163.2 |                 5039 |          1 |              2 |          172.1 |       878 |
| stable      | argmax     | 1/3        | Non-fiction |              2542 |         9.8 |               9.8 |         5320.2 |                 5185 |          1 |              2 |          314   |       578 |
| stable      | popular    | 1/2        | Children    |              3813 |         9.5 |               9.4 |         5370.3 |                 5447 |          1 |              2 |          279.1 |       986 |
| stable      | popular    | 1/2        | Comics      |              3813 |         7.3 |               7.9 |         5526.9 |                 5609 |          1 |              2 |           69.8 |      1464 |
| stable      | popular    | 1/2        | Non-fiction |              3813 |         8.8 |               9.3 |         5712.8 |                 5797 |          1 |              2 |          310.5 |      1103 |
| stable      | popular    | 1/3        | Children    |              2542 |         9.5 |               9.5 |         5078   |                 4976 |          1 |              2 |          314   |       762 |
| stable      | popular    | 1/3        | Comics      |              2542 |         9.4 |               9.5 |         5163.2 |                 5039 |          1 |              2 |          172.1 |       878 |
| stable      | popular    | 1/3        | Non-fiction |              2542 |         9.8 |               9.8 |         5320.2 |                 5185 |          1 |              2 |          314   |       578 |

Per-group welfare change (%), quicksort row order, argmax tie-break:

| fraction   | target      |   Romance |   Young-Adult |   Fantasy |   Mystery |   History |   Children |   Comics |   Non-fiction |
|:-----------|:------------|----------:|--------------:|----------:|----------:|----------:|-----------:|---------:|--------------:|
| 1/2        | Children    |        -0 |             5 |        54 |        24 |        -1 |          0 |      343 |          1600 |
| 1/2        | Comics      |        -0 |             9 |        40 |        20 |        -2 |        215 |        0 |          1100 |
| 1/2        | Non-fiction |        -0 |             9 |        47 |        21 |         2 |        215 |      328 |             0 |
| 1/3        | Children    |        -0 |             4 |        57 |        24 |        -2 |        220 |      326 |          1600 |
| 1/3        | Comics      |        -0 |             6 |        53 |        24 |        -2 |        220 |      325 |          1600 |
| 1/3        | Non-fiction |        -0 |             7 |        53 |        25 |         5 |        220 |      325 |           400 |

## Part B: random romance-user collectives (5 seeds)

| learner   | target      |   alpha |   total |   total_sd |   minority |   k |   n_worse |
|:----------|:------------|--------:|--------:|-----------:|-----------:|----:|----------:|
| tau_1.005 | Children    |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Children    |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Children    |     0.2 |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Children    |     0.3 |     3.8 |        5.1 |      126.5 | 1.4 |     307   |
| tau_1.005 | Children    |     0.5 |     9.4 |        0   |      284   | 2   |     937.4 |
| tau_1.005 | Children    |     0.7 |     8.5 |        0.3 |      275.1 | 2   |    1388   |
| tau_1.005 | Children    |     1   |     9   |        0   |      273.3 | 2   |    1386   |
| tau_1.005 | Comics      |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Comics      |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Comics      |     0.2 |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Comics      |     0.3 |     7.6 |        4.2 |      254   | 1.8 |     691.8 |
| tau_1.005 | Comics      |     0.5 |     7.7 |        0.8 |       67.4 | 2   |    1328.6 |
| tau_1.005 | Comics      |     0.7 |     5   |        0.2 |       69.8 | 2   |    1861.8 |
| tau_1.005 | Comics      |     1   |     5   |        0   |       59.3 | 2   |    1854   |
| tau_1.005 | Non-fiction |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Non-fiction |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.005 | Non-fiction |     0.2 |     9.5 |        0.1 |      313.3 | 2   |     713.6 |
| tau_1.005 | Non-fiction |     0.3 |     9.7 |        0.1 |      301.6 | 2   |     600.6 |
| tau_1.005 | Non-fiction |     0.5 |     9.1 |        0.6 |      306.3 | 2   |     994.6 |
| tau_1.005 | Non-fiction |     0.7 |     7   |        0.4 |      297.7 | 2   |    1487.8 |
| tau_1.005 | Non-fiction |     1   |     6.3 |        0   |      311.6 | 2   |    1613   |
| tau_1.10  | Children    |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Children    |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Children    |     0.2 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Children    |     0.3 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Children    |     0.5 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Children    |     0.7 |     8.5 |        0.3 |      275.1 | 2   |    1388   |
| tau_1.10  | Children    |     1   |     9   |        0   |      273.3 | 2   |    1386   |
| tau_1.10  | Comics      |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Comics      |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Comics      |     0.2 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Comics      |     0.3 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Comics      |     0.5 |     7.7 |        0.8 |       67.4 | 2   |    1328.6 |
| tau_1.10  | Comics      |     0.7 |     5   |        0.2 |       69.8 | 2   |    1861.8 |
| tau_1.10  | Comics      |     1   |     5   |        0   |       59.3 | 2   |    1854   |
| tau_1.10  | Non-fiction |     0   |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Non-fiction |     0.1 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Non-fiction |     0.2 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Non-fiction |     0.3 |     0   |        0   |        0   | 1   |       0   |
| tau_1.10  | Non-fiction |     0.5 |     9.1 |        0.6 |      306.3 | 2   |     994.6 |
| tau_1.10  | Non-fiction |     0.7 |     7   |        0.4 |      297.7 | 2   |    1487.8 |
| tau_1.10  | Non-fiction |     1   |     6.3 |        0   |      311.6 | 2   |    1613   |