import csv
import itertools
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "raw.csv")
REPORT = Path(sys.argv[2] if len(sys.argv) > 2 else "rocksdb-app-results.txt")
CSV = Path(sys.argv[3] if len(sys.argv) > 3 else "summary.csv")
LAYOUTS = ("poisson_daily", "poisson_pulse")
DENSITIES = ("1000", "10000")
TRENDS = ("iid", "block32")
SEEDS = ("101", "202", "303")
BACKENDS = ("bitmaptrie", "rocksdb")
STAGES = ("after_writes", "flushed", "compacted")
MIB = 2**20


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def case(row):
    return tuple(row[x] for x in ("layout", "denom", "temporal", "seed", "backend"))


def load():
    writes, queries, sizes = defaultdict(list), defaultdict(list), {}
    with RAW.open(newline="") as f:
        for row in csv.DictReader(f):
            key = (*case(row), row["stage"])
            values = tuple(int(row[col]) for col in ("n1", "n2", "n3"))
            if row["kind"] == "write":
                writes[key].append(values)
            elif row["kind"] == "query":
                queries[key].append(values)
            else:
                assert row["kind"] == "size" and key not in sizes
                sizes[key] = values
    for workload in itertools.product(LAYOUTS, DENSITIES, TRENDS, SEEDS):
        a, b = ((*workload, name) for name in BACKENDS)
        for mode in ("batch256", "single"):
            left, right = (writes[(*key, mode)] for key in (a, b))
            assert left and [v[:2] for v in left] == [v[:2] for v in right]
            assert mode != "single" or len(left) == 128
        left, right = (queries[(*key, "warm")] for key in (a, b))
        assert len(left) == 64 * 8 and [v[:2] for v in left] == [v[:2] for v in right]
        for key, stage in itertools.product((a, b), STAGES):
            assert sizes[(*key, stage)][0] > 0
    assert len(sizes) == 8 * 3 * 2 * 3
    return writes, queries, sizes


def aggregate(writes, queries, sizes):
    for condition in itertools.product(LAYOUTS, DENSITIES, TRENDS):
        for backend in BACKENDS:
            keys = [(*condition, seed, backend) for seed in SEEDS]
            pairs = []
            full_matches = []
            docs = []
            postings = []
            for key in keys:
                q = queries[(*key, "warm")]
                full_matches.extend(q)
                pairs.extend(q[:64])
                w = writes[(*key, "batch256")] + writes[(*key, "single")]
                docs.append(sum(d for d, _, _ in w))
                postings.append(sum(p for _, p, _ in w))
            row = dict(layout=condition[0], denom=condition[1], temporal=condition[2], backend=backend,
                       documents=int(st.median(docs)), postings=int(st.median(postings)),
                       pairs=len(pairs), pairs_atleast16=sum(v[0] >= 16 for v in pairs))
            for stage in STAGES:
                for i, name in enumerate(("bytes", "allocated_bytes", "sst_bytes")):
                    row[f"{stage}_{name}"] = int(st.median(sizes[(*key, stage)][i] for key in keys))
            for mode in ("batch256", "single"):
                per_seed = [writes[(*key, mode)] for key in keys]
                row[f"{mode}_docs_per_sec"] = st.median(1e9 * sum(d for d, _, _ in seq) / sum(t for _, _, t in seq) for seq in per_seed)
                single_samples = [time / 1e6 for seq in per_seed for _, _, time in seq]
                row[f"{mode}_commit_p50_ms"] = st.median(single_samples)
                row[f"{mode}_commit_p95_ms"] = percentile(single_samples, .95)
            for mode in ("all", "under16", "atleast16"):
                values = [t/1000 for n, _, t in full_matches if mode == "all" or (mode == "under16" and n < 16) or (mode == "atleast16" and n >= 16)]
                row[f"query_{mode}_p50_us"] = st.median(values) if values else ""
                row[f"query_{mode}_p95_us"] = percentile(values, .95) if values else ""
            yield row


def render(results):
    with REPORT.open("w", encoding="utf-8", newline="\n") as out:
        def line(s=""):
            print(s, file=out)
        line("永続BitmapTrieの文書索引とRocksDBの比較")
        line()
        line("前回の時刻生成器を使い、到着順位の先頭2,097,152文書を対象とした。")
        line("同群相関0.050を固定し、日内変動 / 短時間集中、p=1/1000 / 1/10000、")
        line("独立出現 / 32文書ブロック出現の全8条件を、それぞれ3シードで計測した。")
        line("索引に入る語を一つ以上含む文書だけが追加時間の分母となる。")
        line("BitmapTrieは計測対象のstorage.rsを使い、")
        line("書込みは(語ID,文書ID)の組をinsert_batchに渡した。")
        line("プロセス起動、引数処理、標準出力、入力生成は計測外とした。")
        line("RocksDB 9.10.0は1出現を9バイトキー（語1バイト、文書ID 8バイト）で保持。")
        line("Snappy、Bloom 10 bit/キー、4 MiB書込みバッファ、8 MiBブロックキャッシュ。")
        line("追加は両方式ともWALを使い、同期完了まで測定した。RocksDBはsync=true。")
        line("最終128文書は各文書を別々に同期し、それ以外は最大256文書/コミットとした。")
        line("RocksDBは測定中の自動コンパクションを止め、最後に明示flushとcompactを行った。")
        line("検索は再オープン後にウォームアップし、新着順2語ANDの最大16件を返す。")
        line("RocksDBは逆順イテレータ2本でマージし、離れたIDにはseek_for_prevを使用。")
        line("同群32・異群32の固定ペアを8回ずつ測定し、返すID列を元データの正解と照合した。")
        line("単一プロセス、同時書き込みなし。データファイルはext4、CPU 2に固定した。")
        line("サイズは論理ファイル長の総和。実割当バイト数とSST内訳はsummary.csvにある。")
        line("ファイル量とスループットはシード中央値、遅延のp50/p95は3シードの全観測から算出。")
        line()
        for i in range(0, len(results), 2):
            pair = results[i:i+2]
            first = pair[0]
            line(f"{first['layout']} p=1/{first['denom']} 自己相関={first['temporal']}  文書中央値 {first['documents']:,}  出現中央値 {first['postings']:,}")
            line(f"  16件以上に達した検索 {first['pairs_atleast16']}/{first['pairs']} ペア（3シード合計）")
            line("  方式\t追加直後MiB\tflush後MiB\tcompact後MiB\t256文書バッチ文書/秒\t1文書同期ms p50/p95\tAND検索µs p50/p95")
            for r in pair:
                line("\t".join((
                    "  " + r["backend"], *(f"{r[f'{stage}_bytes']/MIB:.4f}" for stage in STAGES),
                    f"{r['batch256_docs_per_sec']:.0f}",
                    f"{r['single_commit_p50_ms']:.4f}/{r['single_commit_p95_ms']:.4f}",
                    f"{r['query_all_p50_us']:.2f}/{r['query_all_p95_us']:.2f}",
                )))
            if first["pairs_atleast16"]:
                line("  16件以上の検索 µs p50/p95  " + "　".join(f"{r['backend']} {r['query_atleast16_p50_us']:.2f}/{r['query_atleast16_p95_us']:.2f}" for r in pair))
            line()
        line("異なる永続化方式のため、BitmapTrieは同期確定時にデータ本体にも反映し、")
        line("RocksDBは同期WALで確定してメモリ表をフラッシュする。インデックス全体の")
        line("圧縮、継続コンパクションのI/O、同時読み書き、コールドキャッシュは本計測の範囲外。")


results = list(aggregate(*load()))
with CSV.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
render(results)
