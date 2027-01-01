.bail on
CREATE TABLE data(id INTEGER PRIMARY KEY, score, label);
BEGIN;
WITH RECURSIVE seq(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM seq WHERE i<10000)
INSERT INTO data SELECT i, i%79, CASE WHEN i%2=0 THEN 'alpha beta' ELSE 'alpha gamma' END FROM seq;
COMMIT;
CREATE INDEX bucket ON data(score,id);
SELECT count(*),sum(id),sum(id*score) FROM data;
BEGIN;
DELETE FROM data WHERE id<101;
SELECT changes();
ROLLBACK;
SELECT a.score,sum(a.id+b.id) FROM data AS a JOIN data AS b ON a.id=b.id-1 WHERE a.score<5 GROUP BY a.score ORDER BY a.score;
CREATE VIRTUAL TABLE articles USING fts5(label);
INSERT INTO articles(rowid,label) SELECT id,label FROM data;
SELECT count(*),sum(rowid) FROM articles WHERE articles MATCH 'beta';
SELECT hex('A '||'B'),42*71,round(10.0/3,6),json_extract('{"x":[1,2,3]}','$.x[2]');
SELECT count(*) FROM data;
PRAGMA integrity_check;
