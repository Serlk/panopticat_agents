"""Write entirely synthetic test files. No user paths, projects or data as input."""

import sys
from pathlib import Path


def main():
    sys.path.insert(0, sys.argv[1])
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(sys.argv[2])
    sample = {
        "split": ["train", "train", "validation", "test"],
        "group": [f"fixture{i}" for i in range(4)],
        "x": [[i] for i in range(4)],
        "y": [0, 1, 0, 1],
    }

    def save(name, table, **kw):
        pq.write_table(
            table, root / (name + ".parquet"), write_page_checksum=True, **kw
        )

    good = pa.table(sample)
    save("good", good, row_group_size=2)
    save("plain", good, compression=None, store_schema=False)
    save(
        "float",
        pa.table(sample | {"x": [[float(i)] for i in range(4)]}),
        compression="zstd",
    )
    save("metadata", good.replace_schema_metadata({b"private": b"reserved"}))
    save("extra", good.append_column("extra", pa.array([0] * 4)))
    save("boolean", pa.table(sample | {"y": [True, False] * 2}))
    save("missing", pa.table(sample | {"x": [[0], [1], [2], [None]]}))
    save("infinite", pa.table(sample | {"x": [[0.0], [1.0], [2.0], [float("inf")]]}))
    save("wide", pa.table(sample | {"x": [[0] * 129] * 4}))
    save("text", pa.table(sample | {"x": [["1"]] * 4}))
    save("repeated", pa.concat_tables([good, good]))
    save("leak", pa.table(sample | {"group": ["A", "B", "C", "B"]}))
    save("sensitive", pa.table(sample | {"group": ["A", "B", "C", "123456789012"]}))
    save("overflow", pa.concat_tables([good] * 2501).combine_chunks())
    save("groups", pa.concat_tables([good] * 33).combine_chunks(), row_group_size=1)
    save(
        "rerank",
        pa.table(
            {
                "split": ["train"] * 2 + ["validation"] * 2 + ["test"] * 2,
                "group": ["A", "A", "B", "B", "C", "C"],
                "x": [[i] for i in range(6)],
                "y": [0, 1] * 3,
            }
        ),
    )
    # A self-contained footer with an external path is not a valid single-file input.
    meta = pq.read_metadata(root / "good.parquet")
    meta.set_file_path("other.parquet")
    meta.write_metadata_file(root / "external.parquet")


if __name__ == "__main__":
    main()
