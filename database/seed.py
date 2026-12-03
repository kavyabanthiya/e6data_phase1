"""Deterministic synthetic e-commerce data generator."""

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import random

import psycopg

SEED = 20261202
DATASET_VERSION = "ecommerce-v1-seed-20261202"
BATCH_SIZE = 2_000
REGIONS = ("north", "south", "east", "west", "central")
STATUSES = ("pending", "paid", "shipped", "cancelled")
BASE_TIME = datetime(2023, 1, 1, tzinfo=timezone.utc)


def _batches(rows, size=BATCH_SIZE):
    batch = []
    for row in rows:
        batch.append(row)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def _insert_batches(cur, statement, rows):
    for batch in _batches(rows):
        cur.executemany(statement, batch)


def seed_database(conn: psycopg.Connection) -> None:
    """Seed once per dataset version; all inserts commit atomically."""
    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM dataset_metadata WHERE dataset_version = %s", (DATASET_VERSION,))
            if cur.fetchone():
                return

            _insert_batches(
                cur,
                "INSERT INTO categories(category_id, name) VALUES (%s, %s)",
                ((i, f"category_{i:02d}") for i in range(1, 21)),
            )

            rng = random.Random(SEED)
            _insert_batches(
                cur,
                "INSERT INTO customers(customer_id, email, created_at, region) VALUES (%s, %s, %s, %s)",
                (
                    (i, f"customer{i:05d}@example.test", BASE_TIME + timedelta(days=rng.randrange(1_400)), rng.choice(REGIONS))
                    for i in range(1, 10_001)
                ),
            )

            product_prices = {}
            def products():
                for i in range(1, 5_001):
                    price = Decimal(rng.randrange(500, 50_000)) / 100
                    product_prices[i] = price
                    yield (i, ((i - 1) % 20) + 1, f"product_{i:04d}", price, rng.random() > 0.04)

            _insert_batches(
                cur,
                "INSERT INTO products(product_id, category_id, name, unit_price, active) VALUES (%s, %s, %s, %s, %s)",
                products(),
            )

            def orders():
                for order_id in range(1, 100_001):
                    customer_id = min(10_000, int(rng.paretovariate(1.5) * 150))
                    customer_id = max(1, customer_id)
                    order_date = BASE_TIME + timedelta(days=rng.randrange(1_400), seconds=rng.randrange(86_400))
                    yield (order_id, customer_id, order_date, rng.choices(STATUSES, weights=(5, 35, 52, 8))[0])

            # Keep order and item construction in bounded batches to limit RAM use.
            order_rows = orders()
            item_number = 1
            while True:
                batch = list(_take(order_rows, BATCH_SIZE))
                if not batch:
                    break
                cur.executemany(
                    "INSERT INTO orders(order_id, customer_id, order_date, status, total_amount) VALUES (%s, %s, %s, %s, 0)",
                    batch,
                )
                item_rows = []
                totals = []
                for order_id, customer_id, order_date, status in batch:
                    total = Decimal("0.00")
                    for _ in range(rng.choices((3, 4, 5, 6, 7), weights=(10, 20, 40, 20, 10))[0]):
                        product_id = rng.randrange(1, 5_001)
                        quantity = rng.randrange(1, 5)
                        price = product_prices[product_id]
                        total += price * quantity
                        item_rows.append((item_number, order_id, product_id, quantity, price))
                        item_number += 1
                    totals.append((total, order_id))
                cur.executemany(
                    "INSERT INTO order_items(order_item_id, order_id, product_id, quantity, unit_price) VALUES (%s, %s, %s, %s, %s)",
                    item_rows,
                )
                cur.executemany("UPDATE orders SET total_amount = %s WHERE order_id = %s", totals)

            cur.execute("INSERT INTO dataset_metadata(dataset_version) VALUES (%s)", (DATASET_VERSION,))
            cur.execute("ANALYZE categories")
            cur.execute("ANALYZE customers")
            cur.execute("ANALYZE products")
            cur.execute("ANALYZE orders")
            cur.execute("ANALYZE order_items")


def _take(iterator, count):
    for _ in range(count):
        try:
            yield next(iterator)
        except StopIteration:
            return
