"""Isolated subprocess only. Accept one in-memory numeric file, never a path."""

import json
import sys

BOUND = 4 * 1024**2


def check(ok):
    if not ok:
        raise ValueError("invalid numeric data")


def convert(pa, pq, raw):
    check(12 <= len(raw) <= BOUND and raw[:4] == raw[-4:] == b"PAR1")
    check(0 < int.from_bytes(raw[-8:-4], "little") <= min(len(raw) - 12, 512 * 1024))
    source = pq.ParquetFile(
        pa.BufferReader(raw),
        pre_buffer=False,
        thrift_string_size_limit=128 * 1024,
        thrift_container_size_limit=4096,
        schema_depth_limit=8,
        page_checksum_verification=True,
        arrow_extensions_enabled=False,
    )
    meta = source.metadata
    check(
        1 <= meta.num_rows <= 10000
        and 1 <= meta.num_row_groups <= 128
        and meta.num_columns == 4
    )
    check(set(meta.metadata or {}) <= {b"ARROW:schema"})
    schema = source.schema_arrow
    check(
        schema.names == ["split", "group", "x", "y"]
        and not schema.metadata
        and not any(f.metadata for f in schema)
    )
    check(
        schema[0].type == schema[1].type == pa.string()
        and pa.types.is_integer(schema[3].type)
    )
    vector = schema[2].type
    check(pa.types.is_list(vector) and not vector.value_field.metadata)
    check(
        pa.types.is_integer(vector.value_type)
        or vector.value_type in (pa.float32(), pa.float64())
    )
    total = declared = 0
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        check(group.num_columns == 4 and 0 < group.num_rows <= meta.num_rows)
        declared += group.num_rows
        for j in range(4):
            chunk = group.column(j)
            check(not chunk.file_path and chunk.total_uncompressed_size > 0)
            check(0 < chunk.num_values <= group.num_rows * (128 if j == 2 else 1))
            total += chunk.total_uncompressed_size
            check(total <= 4 * BOUND)
    check(declared == meta.num_rows)
    output = bytearray()
    count = 0
    for batch in source.iter_batches(batch_size=64, use_threads=False):
        batch.validate(full=True)
        check(not any(c.null_count for c in batch.columns))
        check(all(1 <= n <= 128 for n in batch.column(2).value_lengths().to_pylist()))
        # Bound decoded strings before allocating Python objects for the batch.
        for index, limit in ((0, 10), (1, 63)):
            check(all(value.as_buffer().size <= limit for value in batch.column(index)))
        for row in batch.to_pylist():
            count += 1
            check(count <= meta.num_rows)
            check(None not in row["x"])
            output.extend(
                json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
            )
            check(len(output) <= BOUND)
    check(count == meta.num_rows)
    return output


if __name__ == "__main__":
    sys.path.insert(0, "/arrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    try:
        result = convert(pa, pq, sys.stdin.buffer.read(BOUND + 1))
    except MemoryError:  # Includes ArrowMemoryError. Retry with the same version.
        sys.exit(75)
    except (ValueError, TypeError, OverflowError, OSError, pa.ArrowException):
        sys.exit(65)
    sys.stdout.buffer.write(result)
