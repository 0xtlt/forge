/* Compile with sqlite3.c and -DSQLITE_ENABLE_FTS5. */
#include "sqlite3.h"
#include <stdio.h>
#include <stdlib.h>

static sqlite3 *db;

static void check(int code) {
    if (code != SQLITE_OK) {
        fprintf(stderr, "%d %s\n", code, sqlite3_errmsg(db));
        exit(1);
    }
}

static int row(void *unused, int n, char **values, char **names) {
    (void)unused;
    (void)names;
    for (int i = 0; i < n; ++i)
        printf("%s%s", i ? "|" : "", values[i] ? values[i] : "NULL");
    putchar('\n');
    return 0;
}

static void query(const char *sql) {
    check(sqlite3_exec(db, sql, row, NULL, NULL));
}

int main(void) {
    sqlite3_stmt *insert;
    check(sqlite3_open(":memory:", &db));
    query("CREATE TABLE items(id INTEGER PRIMARY KEY, category, price, tag);"
          "CREATE TABLE categories(id INTEGER PRIMARY KEY, bucket);"
          "WITH RECURSIVE seq(i) AS (SELECT 0 UNION ALL SELECT i+1 FROM seq WHERE i<96)"
          " INSERT INTO categories SELECT i,i%7 FROM seq;"
          "BEGIN;");
    check(sqlite3_prepare_v2(db, "INSERT INTO items VALUES(?1,?2,?3,?4)", -1, &insert, NULL));
    for (int i = 1; i <= 10000; ++i) {
        check(sqlite3_bind_int(insert, 1, i));
        check(sqlite3_bind_int(insert, 2, i % 97));
        check(sqlite3_bind_int(insert, 3, (i * 193) % 5003));
        check(sqlite3_bind_text(insert, 4, i % 3 ? "fresh green tea" : "black tea", -1, SQLITE_STATIC));
        int code = sqlite3_step(insert);
        if (code != SQLITE_DONE) check(code);
        check(sqlite3_reset(insert));
    }
    check(sqlite3_finalize(insert));
    query("COMMIT; CREATE INDEX prices ON items(category,price);"
          "BEGIN; DELETE FROM items WHERE category<20; SELECT changes(); ROLLBACK;"
          "SELECT count(*),sum(id),sum(price*id),min(price),max(price) FROM items;"
          "SELECT c.bucket,count(*),sum(i.price),round(avg(i.price),3)"
          " FROM items i JOIN categories c ON i.category=c.id"
          " GROUP BY c.bucket ORDER BY c.bucket;"
          "SELECT sum(a.price*b.price) FROM items a JOIN items b"
          " ON b.category=a.category AND b.price BETWEEN a.price AND a.price+150;"
          "SELECT json_extract('{\"a\":[2,6]}','$.a[1]'),hex('test'),printf('%.4f',13.0/7);"
          "CREATE VIRTUAL TABLE docs USING fts5(tag);"
          "INSERT INTO docs(rowid,tag) SELECT id,tag FROM items;"
          "SELECT count(*),sum(rowid) FROM docs WHERE docs MATCH 'green AND tea';"
          "PRAGMA integrity_check;");
    check(sqlite3_close(db));
    return 0;
}
