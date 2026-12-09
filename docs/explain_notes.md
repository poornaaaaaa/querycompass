# Reading EXPLAIN plans: three TPC-H queries, node by node

Week 1, days 1-2 of the plan: "You can explain a plan node by node for 3 queries." These are the three walkthroughs to practise on. Each plan was captured on 9 Dec 2026 from the development database (TPC-H SF 0.1) with

```sql
SET max_parallel_workers_per_gather = 0;   -- as in every timed run (protocol section 1)
EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) <query>;
```

after one warm-up run of the same query. The queries are the first `q6_like`, `q3_like` and `q12_like` queries of `data/workloads/tpch_templates_seed42.sql` (queries 2, 9 and 10 of workload `tpch_templates_seed42`). To repeat any of them, ask Claude Code for the explain-plan skill, or paste the query after the two lines above in `docker compose exec db psql -U postgres -d querycompass`.

The times here come from one EXPLAIN ANALYZE run each, so they are higher than the label medians quoted at the end of each section (median of 5 warm runs in the label session). EXPLAIN ANALYZE also adds the cost of timing every node. Compare times within one plan, not across the two sources.

## How to read a node

Read a plan **from the leaves up**: the most indented nodes run first and pass their rows to their parent.

| Field | Meaning |
|---|---|
| estimated rows (`Plan Rows`) | what the planner expected the node to return, **per loop** |
| actual rows (`Actual Rows`) | what it really returned, **per loop, rounded down** |
| loops | how many times the node ran (an inner side of a nested loop runs once per outer row) |
| cost | planner units; the first number is the start-up cost, the second the total. Only comparable within one database |
| buffers hit / read | 8 kB pages found in PostgreSQL's shared buffers / fetched from outside them (the operating system's file cache or the disk) |
| rows removed by filter | rows the node read and threw away; a large number is a hint that an index could help |

The ratio estimated ÷ actual rows says how wrong the planner was. Near 1 is good; 10 or more can lead to a bad plan.

## 1. `q6_like`: one table, a range filter (query 2)

```sql
SELECT sum(l_extendedprice * l_discount) AS revenue FROM lineitem
WHERE l_shipdate >= DATE '1992-12-17' AND l_shipdate < DATE '1992-12-17' + INTERVAL '1 year'
  AND l_discount BETWEEN 0.07 AND 0.09 AND l_quantity < 22;
```

Planning 0.10 ms, execution 61.3 ms.

```
Aggregate (Plain)                        est 1      act 1      loops 1   hit 417  read 10,871
└─ Seq Scan on lineitem                  est 10,296 act 10,220 loops 1   hit 417  read 10,871
     Filter: l_shipdate range AND l_discount BETWEEN AND l_quantity < 22
     Rows removed by filter: 590,352
```

1. **Seq Scan on lineitem.** Reads every page of the table (about 11,300 pages) and keeps the rows that pass all four conditions. Estimated 10,296 rows, actual 10,220: a ratio of 1.01, almost perfect, because the four conditions are on independent columns and the statistics describe each one well. It was chosen because no index exists on any filtered column; the primary key `(l_orderkey, l_linenumber)` cannot help. 590,352 of about 600,000 rows were read for nothing.
   Buffers: only 417 pages were hits and 10,871 were reads, even after a warm-up run. A sequential scan of a table bigger than a quarter of `shared_buffers` (128 MB here) uses a small ring of buffers so it does not flush the cache, so its pages come back from the operating system's file cache each time. "Read" does not always mean the disk.
2. **Aggregate (Plain).** One `sum` over all rows, no grouping, so one output row: estimated 1, actual 1.

**Worst misestimate:** none worth the name (1.01).
**Index that could change the plan:** the filter keeps under 2% of the rows, so a B-tree on the range column lets PostgreSQL read only that slice. In the label run, `lineitem(l_shipdate)` gave a **measured 2.00x** speedup for this query (23.7 ms → 11.9 ms), `lineitem(l_discount)` 1.55x and `lineitem(l_quantity)` 1.03x.

## 2. `q3_like`: a three-table join with a top-10 (query 9)

```sql
SELECT l_orderkey, sum(l_extendedprice * (1 - l_discount)) AS revenue, o_orderdate, o_shippriority
FROM customer, orders, lineitem
WHERE c_mktsegment = 'FURNITURE' AND c_custkey = o_custkey AND l_orderkey = o_orderkey
  AND o_orderdate < DATE '1993-09-19' AND l_shipdate > DATE '1993-09-19'
GROUP BY l_orderkey, o_orderdate, o_shippriority ORDER BY revenue DESC, o_orderdate LIMIT 10;
```

Planning 0.30 ms, execution 34.2 ms. Every page was a buffer hit (33,403 hits, 0 reads).

```
Limit                                         est 10     act 10    loops 1
└─ Sort (top-N heapsort)                      est 22,954 act 10    loops 1
   └─ HashAggregate                           est 22,954 act 1,092 loops 1
      └─ Nested Loop                          est 22,954 act 2,865 loops 1
         ├─ Hash Join (o_custkey = c_custkey) est 7,485  act 7,491 loops 1
         │  ├─ Seq Scan on orders             est 38,876 act 38,771 loops 1   removed 111,229
         │  │    Filter: o_orderdate < '1993-09-19'
         │  └─ Hash                           est 2,888  act 2,888 loops 1
         │     └─ Seq Scan on customer        est 2,888  act 2,888 loops 1    removed 12,112
         │          Filter: c_mktsegment = 'FURNITURE'
         └─ Index Scan using lineitem_pkey    est 4      act 0     loops 7,491  hit 30,394
              Index Cond: l_orderkey = orders.o_orderkey
              Filter: l_shipdate > '1993-09-19'         removed 4 per loop
```

1. **Seq Scan on customer** keeps the FURNITURE customers: estimated 2,888, actual 2,888 (ratio 1.00). `c_mktsegment` has only five values, and the statistics know their frequencies exactly.
2. **Hash** builds an in-memory hash table of those 2,888 customers, keyed by `c_custkey`.
3. **Seq Scan on orders** keeps orders before the date: 38,876 estimated, 38,771 actual (1.00).
4. **Hash Join** probes the hash table with each order's `o_custkey`: 7,485 estimated, 7,491 actual (1.00). A hash join was chosen because both inputs are thousands of rows with no useful index on `o_custkey`.
5. **Index Scan using lineitem_pkey**, the inner side of the **Nested Loop**, runs **7,491 times**, once per joined order. Each time it looks up that order's line items through the primary key (`l_orderkey` is its first column) and then filters on `l_shipdate`. Estimated 4 rows per loop, actual 0: the real average is 2,865 ÷ 7,491 = 0.38, and "actual rows" is rounded down. A nested loop with an index lookup was chosen because the planner expected few orders and cheap lookups.
6. **Nested Loop** output: estimated 22,954, actual 2,865, an **8.0x overestimate**.
7. **HashAggregate** groups by order: estimated 22,954 groups, actual 1,092 (21x too many).
8. **Sort (top-N heapsort)** keeps only the 10 best rows while sorting, so it never sorts all 1,092 groups.
9. **Limit** returns those 10 rows.

**Worst misestimate:** the Nested Loop and everything above it, 8x at the join and 21x at the aggregate. The cause is **correlation**. The planner multiplies the selectivity of `o_orderdate < D` by that of `l_shipdate > D` as if they were independent. But a line item ships soon after its order, so an order placed *before* D rarely has line items shipped *after* D. This is the independence assumption failing, which is the problem QueryCompass's synthetic workload is built around. Here the error did not lead to a bad plan, because the top-10 sort absorbs it.
**Index that could change the plan:** a composite `lineitem(l_orderkey, l_shipdate)` lets the lookup apply the date condition inside the index (an Index Cond instead of a Filter), so the 4 rows per loop are never fetched. In the label run it gave a **measured 1.57x** (19.8 ms → 12.6 ms) and cut the pages touched from 33,403 to 26,645. `orders(o_orderdate)` gave 1.22x; `customer(c_mktsegment)` gave 1.02x, which is noise.

## 3. `q12_like`: a selective lineitem filter joined to orders (query 10)

```sql
SELECT l_shipmode, sum(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END) AS high_line_count,
       sum(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 END) AS low_line_count
FROM orders, lineitem
WHERE o_orderkey = l_orderkey AND l_shipmode IN ('RAIL', 'REG AIR')
  AND l_commitdate < l_receiptdate AND l_shipdate < l_commitdate
  AND l_receiptdate >= DATE '1996-08-01' AND l_receiptdate < DATE '1996-08-01' + INTERVAL '1 year'
GROUP BY l_shipmode ORDER BY l_shipmode;
```

Planning 0.14 ms, execution 98.5 ms.

```
GroupAggregate (l_shipmode)                     est 7      act 2      loops 1
└─ Sort (quicksort, l_shipmode)                 est 2,882  act 3,163  loops 1
   └─ Hash Join (o_orderkey = l_orderkey)       est 2,882  act 3,163  loops 1   hit 8,662 read 5,274
      ├─ Seq Scan on orders                     est 150,000 act 150,000 loops 1  hit 2,648
      └─ Hash                                   est 2,882  act 3,163  loops 1
         └─ Seq Scan on lineitem                est 2,882  act 3,163  loops 1   removed 597,409
              Filter: l_shipmode = ANY ('{RAIL,"REG AIR"}') AND l_commitdate < l_receiptdate
                      AND l_shipdate < l_commitdate AND l_receiptdate in one year
```

1. **Seq Scan on lineitem** applies five conditions and keeps 3,163 of about 600,000 rows. Estimated 2,882 (ratio 0.91, slightly low). Two conditions compare two columns of the same row (`l_commitdate < l_receiptdate`, `l_shipdate < l_commitdate`). The planner cannot estimate those from per-column statistics and uses a fixed default guess, yet the result is close here. `IN ('RAIL', 'REG AIR')` is printed as `= ANY (array)`.
2. **Hash** builds a hash table of those 3,163 rows on `l_orderkey`. The planner hashes the **smaller** input, here the filtered line items, not the orders.
3. **Seq Scan on orders** reads all 150,000 orders (no filter on orders).
4. **Hash Join** probes with every order and finds the 3,163 matches (estimate 2,882, 0.91).
5. **Sort (quicksort)** orders the 3,163 rows by `l_shipmode`, in memory.
6. **GroupAggregate** walks the sorted rows and emits one row per ship mode: estimated 7 (the number of distinct ship modes), actual 2, because the filter kept only two modes. The planner does not carry the `IN` list into the group estimate.

**Worst misestimate:** the group count, 7 vs 2 (3.5x), which does no harm. The row estimates are within 10%.
**Index that could change the plan:** 597,409 rows are read and thrown away in the lineitem scan. An index whose first column is the equality column `l_shipmode`, followed by the range column `l_receiptdate`, lets PostgreSQL read only those two ship modes inside the date range. In the label run, `lineitem(l_shipmode, l_receiptdate)` gave a **measured 2.96x** (50.9 ms → 17.2 ms), the best of six candidates. `lineitem(l_receiptdate)` alone gave 2.16x and `lineitem(l_shipmode)` alone 1.72x. The wrong column order, `lineitem(l_orderkey, l_receiptdate)`, gave 0.96x: no gain, because a B-tree is only useful from its leading column.

## Check yourself

For each plan, without looking: name every node from the leaves up, say what one loop of it returns, and point to the worst estimate. Then answer:

1. Why does the `q3_like` index scan show "actual rows 0" when 2,865 rows come out of the join?
2. Why does `q6_like` show buffer reads even after a warm-up run?
3. Why is `(l_shipmode, l_receiptdate)` a better index than `(l_receiptdate, l_shipmode)` for `q12_like`? (Equality columns first, then the range column.)
4. Which misestimate in these three plans comes from correlated columns, and which workload of this project is built to provoke it?
